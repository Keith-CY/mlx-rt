//! Which decoding sequences a step asks for proposed tokens, and how many, when speculation
//! adapts to what it is worth ([`Speculation::adaptive`](super::Speculation::adaptive)).
//!
//! A step with proposed tokens costs more than a plain decoding step: more rows through every
//! layer, and it cannot be sent to the GPU before the step before it is read, so the time of
//! building it is not hidden. It pays where enough of the proposed tokens are accepted, and the
//! rows of a step cost more the more there are: so the step's proposals are chosen from what
//! each sequence's proposals have been worth lately and what steps of each size have cost.
//!
//! - [`Record`]: per sequence, the share of checked positions accepted and of asks answered,
//!   both decayed so that the last few steps count most; how many tokens it is asked for at most
//!   (two more after a step that accepted all, one fewer after one that did not, as the
//!   heuristic schedule of Hugging Face transformers' assisted generation does); and a back-off:
//!   a sequence that is not asked for a while is asked again with its record as at the start
//!   (when that pays, as it does for a new request), after 16 steps, then 32, and so on up to
//!   256 while those probes fail. A probe of one token would not do: where a step that asks
//!   costs a restart of the steps sent ahead, one token rarely pays, and a sequence that once
//!   backed off would never be asked again.
//! - [`Curve`]: the measured time of a step by its number of rows, one for steps sent ahead, one
//!   for steps waited for and one for the steps sent ahead but built while nothing ran (after
//!   one waited for), filled in as steps run, without the time the proposer took (a draft model
//!   reading a prompt would otherwise make a plain step look slow); the proposer's own time is
//!   counted apart, per token of the longest proposal and by the number of sequences asked. A
//!   new time counts as one and a half times the known one at most: one step in thirty that
//!   takes five times as long would otherwise make plain steps look slow and proposals cheap. Nothing is proposed until a plain step
//!   of as many sequences has been measured in the last [`STALE`] steps: the time of a step
//!   grows with the context, and what proposals cost is weighed against what a plain step
//!   costs now. A step waited for measured longer ago than [`STALE_ROWS`] steps is not used
//!   either, so that one slow step (the machine busy with something else for a moment) keeps
//!   nothing from being tried for good; that is longer, because measuring it again means
//!   asking for proposals that may not pay, and a draft model reading again what the sequences
//!   gained meanwhile. The first time measured at a number of rows is not used at all: the
//!   first step of a shape pays for compiling the GPU's kernels for it, many times what it
//!   costs after.
//! - [`choose`]: vLLM's adaptive verification (`vllm/v1/worker/gpu/spec_decode/
//!   adaptive_verification.py`, Apache-2.0) ranks every proposal slot of every request by the
//!   chance that it and every slot before it are accepted and takes the number of slots that
//!   gives the most expected tokens per unit of step time, from profiled step costs. The same
//!   here, with the measured curves, against the plain step sent ahead: a step that asks is a
//!   step waited for if a proposer gives something and a plain one built while nothing ran if
//!   none does, and the plain step after it is built while nothing runs too; it must be
//!   expected to give [`GAIN`] times the plain step's tokens per millisecond; and no request's
//!   expected rate of tokens may fall below [`SLACK`] of what the plain step gives it: one
//!   request's proposals do not slow the others' tokens.

/// The weight of what came before against a new outcome
const DECAY: f64 = 0.7;
/// What a sequence's record starts at: four positions checked and three and a bit accepted,
/// asked once and answered: proposals are tried before anything is known of them
const PRIOR_RATE: f64 = 0.8;
const PRIOR_WEIGHT: f64 = 2.0;
/// How many tokens a sequence is asked for at most at the start and after a back-off
const FIRST_CAP: usize = 3;
/// Steps without being asked before a sequence is asked again, at first and at most
const QUIET: u32 = 16;
const MOST_QUIET: u32 = 256;
/// The share of its plain rate that no request's expected rate of tokens falls below
pub(crate) const SLACK: f64 = 0.95;
/// How much more a step with proposals must be expected to give than a plain step, in tokens
/// per millisecond: what it is weighed by are estimates, of a few steps each
const GAIN: f64 = 1.05;
/// The weight of a new measurement of a step's time
const NEW_TIME: f64 = 0.25;
/// How many times the time known a new measurement counts as at most: one step that took six
/// times as long (the machine busy, a buffer made anew) is not what steps cost
const SPIKE: f64 = 1.5;
/// Steps after which the measured time of a plain step is not used
pub(crate) const STALE: u64 = 256;
/// Steps after which the measured time of a step waited for is not used
pub(crate) const STALE_ROWS: u64 = 4096;
/// Rows the curves keep a time for
const MOST_ROWS: usize = 1024;

/// What a sequence's proposals have been worth lately.
#[derive(Clone, Debug)]
pub(crate) struct Record {
    /// Positions checked (up to and including the first not accepted) and accepted, decayed
    checked: f64,
    accepted: f64,
    /// Times asked, and times the proposer gave something, decayed
    asked: f64,
    answered: f64,
    /// The most tokens it is asked for
    cap: usize,
    /// Steps it could have been asked and was not, since it last was; and after how many such
    /// steps it is asked again from the start
    idle: u32,
    quiet: u32,
}

impl Default for Record {
    fn default() -> Record {
        Record {
            checked: PRIOR_WEIGHT,
            accepted: PRIOR_WEIGHT * PRIOR_RATE,
            asked: 1.0,
            answered: 1.0,
            cap: FIRST_CAP,
            idle: 0,
            quiet: QUIET,
        }
    }
}

impl Record {
    /// The chance that a proposed token is accepted, its predecessors having been
    pub(crate) fn rate(&self) -> f64 {
        self.accepted / self.checked
    }

    /// The chance that the proposer gives something when asked
    pub(crate) fn answers(&self) -> f64 {
        self.answered / self.asked
    }

    pub(crate) fn cap(&self) -> usize {
        self.cap
    }

    /// The sequence was asked, and the proposer gave `given` tokens.
    pub(crate) fn asked(&mut self, given: usize) {
        self.idle = 0;
        self.asked = self.asked * DECAY + 1.0;
        self.answered = self.answered * DECAY + (given > 0) as u8 as f64;
    }

    /// `proposed` tokens were checked and the first `accepted` of them accepted.
    pub(crate) fn checked(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        self.checked = self.checked * DECAY + (accepted + 1).min(proposed) as f64;
        self.accepted = self.accepted * DECAY + accepted as f64;
        self.cap = match accepted == proposed {
            true => self.cap.max(proposed) + 2,
            false => self.cap.saturating_sub(1).max(1),
        };
        if accepted > 0 {
            self.quiet = QUIET;
        }
    }

    /// A step went by in which the sequence could have been asked and was not. After `quiet`
    /// of them, its record is as at the start again, and the next back-off is twice as long
    /// (unless the probe has something accepted).
    pub(crate) fn passed(&mut self) {
        self.idle += 1;
        if self.idle >= self.quiet {
            let quiet = (self.quiet * 2).min(MOST_QUIET);
            *self = Record { quiet, ..Record::default() };
        }
    }
}

/// The measured time of a step, in milliseconds, by its number of rows.
#[derive(Clone, Debug)]
pub(crate) struct Curve {
    ms: Vec<f64>,
    /// The step of the last measurement at each number of rows
    when: Vec<u64>,
    /// How many times each was measured
    seen: Vec<u32>,
}

impl Default for Curve {
    fn default() -> Curve {
        Curve { ms: vec![f64::NAN; MOST_ROWS + 1], when: vec![0; MOST_ROWS + 1], seen: vec![0; MOST_ROWS + 1] }
    }
}

impl Curve {
    /// A step of `rows` rows took `ms` at step `now`. The first at a number of rows is not used
    /// (it compiled kernels); one after [`STALE`] steps without replaces what was there; any
    /// other counts as [`SPIKE`] times what was there at most.
    pub(crate) fn add(&mut self, rows: usize, ms: f64, now: u64) {
        let Some(slot) = self.ms.get_mut(rows) else { return };
        let seen = &mut self.seen[rows];
        *seen = seen.saturating_add(1);
        let stale = now.saturating_sub(self.when[rows]) > STALE;
        *slot = match *seen {
            1 => f64::NAN,
            2 => ms,
            _ if stale || slot.is_nan() => ms,
            _ => *slot + NEW_TIME * (ms.min(*slot * SPIKE) - *slot),
        };
        self.when[rows] = now;
    }

    /// The time at `rows` measured since step `since`, or on the line between two such
    /// measurements below and above.
    pub(crate) fn recent(&self, rows: usize, since: u64) -> Option<f64> {
        let fresh = |r: usize| !self.ms[r].is_nan() && self.when[r] >= since;
        if rows > MOST_ROWS {
            return None;
        }
        if fresh(rows) {
            return Some(self.ms[rows]);
        }
        let below = (1..rows).rev().find(|&r| fresh(r))?;
        let above = (rows + 1..self.ms.len()).find(|&r| fresh(r))?;
        let (t0, t1) = (self.ms[below], self.ms[above]);
        Some(t0 + (t1 - t0) * (rows - below) as f64 / (above - below) as f64)
    }

    /// The time at `rows`: measured since step `since`, or on the line between the nearest such
    /// measurements below and above, or beyond the last below on the steeper of the lines from
    /// the one before it and from `floor`, a point below every measured one. None when nothing
    /// tells.
    pub(crate) fn at(&self, rows: f64, floor: Option<(f64, f64)>, since: u64) -> Option<f64> {
        let fresh = move |r: usize| !self.ms[r].is_nan() && self.when[r] >= since;
        let below = move |from: f64| (1..self.ms.len()).rev().filter(move |&r| r as f64 <= from && fresh(r));
        let above = (1..self.ms.len()).find(|&r| r as f64 >= rows && fresh(r));
        let mut lower = below(rows).map(|r| (r as f64, self.ms[r]));
        let first = lower.next().or(floor.filter(|&(r, _)| r <= rows));
        match (first, above) {
            (Some((r, ms)), _) if r == rows => Some(ms),
            (Some((r0, t0)), Some(r1)) => {
                let t1 = self.ms[r1];
                Some(t0 + (t1 - t0) * (rows - r0) / (r1 as f64 - r0))
            }
            (None, Some(r1)) => Some(self.ms[r1]),
            (Some((r0, t0)), None) => {
                // the steeper of the last two measured and the line from the floor: rows cost
                // more each the more there are
                let slope = |(r1, t1): (f64, f64)| (t0 - t1).max(0.0) / (r0 - r1);
                let local = lower.next().map(slope);
                let wide = floor.filter(|&(r, _)| r < r0).map(slope);
                match (local, wide) {
                    (None, None) => None,
                    (a, b) => Some(t0 + a.unwrap_or(0.0).max(b.unwrap_or(0.0)) * (rows - r0)),
                }
            }
            (None, None) => None,
        }
    }
}

/// The step times measured so far, without the time spent in the proposer: steps sent before
/// the step before them was read, by number of sequences; steps waited for, by number of rows;
/// steps sent ahead after one that was waited for (built while nothing ran), by number of
/// sequences. And the proposer's time for each token of the longest proposal it gave, by the
/// number of sequences it was asked about.
#[derive(Clone, Debug)]
pub(crate) struct Costs {
    pub(crate) ahead: Curve,
    pub(crate) waited: Curve,
    pub(crate) after: Curve,
    pub(crate) proposer: Curve,
    /// The batcher's step count
    pub(crate) now: u64,
}

impl Default for Costs {
    fn default() -> Costs {
        Costs {
            ahead: Curve::default(),
            waited: Curve::default(),
            after: Curve::default(),
            proposer: Curve::default(),
            now: 0,
        }
    }
}

impl Costs {
    /// The proposer took `ms` for proposals to `asked` sequences of which the longest had
    /// `longest` tokens. Like a step's time, the first for a number of sequences is not used: a
    /// draft model's first passes of a shape compile its kernels.
    pub(crate) fn proposed(&mut self, ms: f64, longest: usize, asked: usize) {
        if longest == 0 {
            return;
        }
        self.proposer.add(asked, ms / longest as f64, self.now);
    }

    /// What the proposer takes for each token of the longest proposal when `asked` sequences
    /// are asked: measured in the last [`STALE_ROWS`] steps at that number or around it, or at
    /// the nearest number below; nothing when not measured, so that it is.
    fn proposing(&self, asked: usize) -> f64 {
        let since = self.now.saturating_sub(STALE_ROWS);
        let asked = asked.min(MOST_ROWS);
        let below = || (1..asked).rev().find(|&r| self.proposer.recent(r, since).is_some());
        self.proposer
            .at(asked as f64, None, since)
            .or_else(|| below().and_then(|r| self.proposer.recent(r, since)))
            .unwrap_or(0.0)
    }

    /// What a plain decoding step of `sequences` costs now: sent ahead, or else waited for,
    /// measured in the last [`STALE`] steps.
    fn plain(&self, sequences: usize) -> Option<f64> {
        let since = self.now.saturating_sub(STALE);
        self.ahead.recent(sequences, since).or_else(|| self.waited.recent(sequences, since))
    }
}

/// A decoding sequence that may be asked for proposed tokens: the most it may be asked for (its
/// request, the batcher's bounds, its block), and its record.
pub(crate) struct Candidate<'a> {
    pub(crate) most: usize,
    pub(crate) record: &'a Record,
}

/// How many tokens to ask each of `candidates` for, in a step of `sequences` decoding sequences
/// (the candidates among them): none for all when a plain step is worth more. None when no
/// recent plain step of as many sequences was measured: a plain step, which is.
pub(crate) fn choose(sequences: usize, candidates: &[Candidate<'_>], costs: &Costs) -> Option<Vec<usize>> {
    let ask: Vec<usize> = candidates.iter().map(|c| c.most.min(c.record.cap())).collect();
    let b = sequences as f64;
    let plain = costs.plain(sequences)?;
    let since = costs.now.saturating_sub(STALE);
    // a step that asks is not sent ahead, and neither is the plain step after it, built while
    // nothing runs: that one costs `restart` more than a plain step sent ahead (and so does
    // the step that asks when nothing comes of it)
    let restart = costs.after.recent(sequences, since).map_or(0.0, |after| (after - plain).max(0.0));
    // the step checking proposals is waited for: from a plain step waited for, once measured
    let rows_since = costs.now.saturating_sub(STALE_ROWS);
    let base =
        costs.waited.recent(sequences, rows_since).or_else(|| costs.after.recent(sequences, since)).unwrap_or(plain);
    let base = base.max(plain);
    // every slot: the chance it is filled and accepted, the chance it is filled, its sequence
    let mut slots: Vec<(f64, f64, usize)> = Vec::new();
    for (i, (candidate, &most)) in candidates.iter().zip(&ask).enumerate() {
        let (rate, answers) = (candidate.record.rate(), candidate.record.answers());
        let mut survive = answers;
        for _ in 0..most {
            survive *= rate;
            slots.push((survive, answers, i));
        }
    }
    slots.sort_by(|a, b| b.0.total_cmp(&a.0));
    // expected tokens per sequence beyond its one, and slots taken; sequences that are not
    // candidates have none
    let mut extra = vec![0.0; candidates.len()];
    let mut count = vec![0; candidates.len()];
    let mut without = sequences.max(candidates.len());
    let (mut tokens, mut filled, mut silent, mut longest, mut asked) = (b, 0.0, 1.0, 0, 0);
    let (mut best, mut taken) = (GAIN * b / plain, 0);
    for (n, &(survive, answers, i)) in slots.iter().enumerate() {
        if count[i] == 0 {
            without -= 1;
            asked += 1;
            silent *= 1.0 - answers;
        }
        count[i] += 1;
        longest = longest.max(count[i]);
        extra[i] += survive;
        tokens += survive;
        filled += answers;
        // the step checks proposals if any proposer gives some, with the rows they give then;
        // else it is a plain step, not sent ahead
        let any = 1.0 - silent;
        let rows = b + if any > 0.0 { filled / any } else { 0.0 };
        // unmeasured: as cheap as a plain step waited for, so that it is tried and measured
        let checking = costs.waited.at(rows, Some((b, base)), rows_since).unwrap_or(base)
            + costs.proposing(asked) * longest as f64;
        let time = (any * checking + (1.0 - any) * plain + restart).max(f64::MIN_POSITIVE);
        let least = match without {
            0 => 1.0 + extra.iter().copied().fold(f64::INFINITY, f64::min),
            _ => 1.0,
        };
        let fair = least / time >= SLACK / plain;
        if fair && tokens / time > best {
            (best, taken) = (tokens / time, n + 1);
        }
    }
    let mut chosen = vec![0; candidates.len()];
    for &(_, _, i) in &slots[..taken] {
        chosen[i] += 1;
    }
    Some(chosen)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rows` measured at `ms` at step `now`, after a first measurement that compiled kernels
    fn measure(curve: &mut Curve, rows: usize, ms: f64, now: u64) {
        curve.add(rows, 100.0 * ms, now);
        curve.add(rows, ms, now);
    }

    /// Plain steps of `b` sequences at `plain` ms sent ahead; steps waited for at `base` ms plus
    /// `per_row` for every row beyond the first, measured at 1 to 64 rows.
    fn costs(b: usize, plain: f64, base: f64, per_row: f64) -> Costs {
        let mut costs = Costs { now: 1000, ..Costs::default() };
        measure(&mut costs.ahead, b, plain, 1000);
        for rows in 1..=64 {
            measure(&mut costs.waited, rows, base + per_row * (rows - 1) as f64, 1000);
        }
        measure(&mut costs.after, b, base + per_row * (b - 1) as f64, 1000);
        costs
    }

    fn record(rate: f64, cap: usize) -> Record {
        Record { checked: 100.0, accepted: 100.0 * rate, cap, ..Record::default() }
    }

    #[test]
    fn proposals_that_pay_are_asked_for_and_others_not() {
        // one sequence: 7.4 ms a plain step sent ahead, 9.4 + 2 per proposed token waited for
        let costs = costs(1, 7.4, 9.4, 2.0);
        let ask = |rate: f64| choose(1, &[Candidate { most: 10, record: &record(rate, 10) }], &costs).unwrap()[0];
        // nearly always right: as many as allowed; rarely: none
        assert_eq!(ask(0.99), 10);
        assert_eq!(ask(0.2), 0);
        // in between, fewer than allowed
        let middle = ask(0.85);
        assert!(middle > 0 && middle < 10, "{middle}");
        // a proposer that seldom gives anything, however right: a step that asks is not sent
        // ahead, and that alone costs more than its proposals are worth
        let seldom = Record { asked: 10.0, answered: 0.2, ..record(0.99, 10) };
        assert_eq!(choose(1, &[Candidate { most: 10, record: &seldom }], &costs).unwrap(), vec![0]);
    }

    #[test]
    fn one_request_does_not_slow_the_others() {
        // eight sequences, one of them proposing what is always accepted, rows cheap: its tokens
        // would be worth the step's cost overall, but the other seven would get theirs more slowly
        let costs = costs(8, 13.8, 16.0, 0.3);
        let sure = record(1.0, 10);
        let candidates = [Candidate { most: 10, record: &sure }];
        assert_eq!(choose(8, &candidates, &costs), Some(vec![0]));
        // where every sequence proposes what is accepted, they all go faster
        let all: Vec<Candidate<'_>> = (0..8).map(|_| Candidate { most: 4, record: &sure }).collect();
        assert!(choose(8, &all, &costs).unwrap().iter().all(|&k| k > 0));
    }

    #[test]
    fn plain_steps_are_measured_first_and_proposals_then_tried() {
        let record = Record::default();
        let candidates = [Candidate { most: 10, record: &record }];
        let mut costs = Costs::default();
        assert_eq!(choose(1, &candidates, &costs), None);
        // the first plain step compiled kernels; the second is measured; a step with proposals
        // is not: tried at its cost
        costs.ahead.add(1, 70.0, 0);
        assert_eq!(choose(1, &candidates, &costs), None);
        costs.ahead.add(1, 7.0, 0);
        assert_eq!(choose(1, &candidates, &costs), Some(vec![FIRST_CAP]));
        // and so is one whose first time paid for compiling kernels
        costs.waited.add(1 + FIRST_CAP, 700.0, 0);
        assert_eq!(choose(1, &candidates, &costs), Some(vec![FIRST_CAP]));
        // the plain step's time gets old: measured again first
        costs.now = STALE + 1;
        assert_eq!(choose(1, &candidates, &costs), None);
        // measured at other numbers of sequences around it is as good
        measure(&mut costs.ahead, 4, 12.0, STALE);
        assert_eq!(choose(1, &candidates, &costs), None);
        costs.ahead.add(1, 7.0, STALE);
        assert_eq!(choose(2, &candidates, &costs), Some(vec![FIRST_CAP]));
    }

    #[test]
    fn a_record_backs_off_and_comes_back() {
        let mut record = Record::default();
        record.asked(3);
        record.checked(3, 0);
        assert!(record.rate() < 0.5);
        for quiet in [16, 32, 64, 128, 256, 256] {
            for _ in 0..quiet - 1 {
                record.passed();
                assert!(record.rate() < 0.5);
            }
            record.passed();
            // a probe: the record as at the start
            assert_eq!((record.rate(), record.cap()), (PRIOR_RATE, FIRST_CAP));
            record.asked(3);
            record.checked(3, 0);
        }
        // a probe with something accepted: the back-off starts over
        for _ in 0..MOST_QUIET {
            record.passed();
        }
        record.asked(1);
        record.checked(1, 1);
        assert_eq!(record.quiet, QUIET);
        // a run of full acceptances asks for more each time
        let mut record = Record::default();
        for cap in [5, 7, 9] {
            record.checked(record.cap(), record.cap());
            assert_eq!(record.cap(), cap);
        }
    }

    #[test]
    fn curves_interpolate_and_extend() {
        let mut curve = Curve::default();
        assert_eq!(curve.at(3.0, None, 0), None);
        // the first time at a number of rows is not used
        curve.add(2, 1000.0, 1);
        assert_eq!(curve.at(2.0, None, 0), None);
        curve.add(2, 10.0, 1);
        assert_eq!(curve.at(2.0, None, 0), Some(10.0));
        assert_eq!(curve.at(1.0, None, 0), Some(10.0));
        assert_eq!(curve.at(3.0, None, 0), None);
        assert_eq!(curve.at(3.0, Some((1.0, 8.0)), 0), Some(12.0));
        measure(&mut curve, 6, 18.0, 2);
        assert_eq!(curve.at(4.0, None, 0), Some(14.0));
        assert_eq!(curve.at(8.0, None, 0), Some(22.0));
        curve.add(6, 22.0, 3);
        assert_eq!(curve.at(6.0, None, 0), Some(19.0));
        assert_eq!(curve.recent(4, 1), Some(14.5));
        assert_eq!(curve.recent(4, 2), None);
        assert_eq!(curve.recent(6, 3), Some(19.0));
        // measured too long ago: not used, and the next time replaces it
        assert_eq!(curve.at(6.0, None, 4), None);
        curve.add(6, 30.0, 4 + STALE);
        assert_eq!(curve.at(6.0, None, 4), Some(30.0));
        // one slow step counts as one and a half times what is known
        curve.add(6, 300.0, 5 + STALE);
        assert_eq!(curve.at(6.0, None, 4), Some(30.0 + 0.25 * 15.0));
    }

    #[test]
    fn the_proposers_time_is_counted_by_the_sequences_asked() {
        // one sequence, proposals always accepted: 7.4 ms plain, 9.4 + 2 per row waited for
        let mut costs = costs(1, 7.4, 9.4, 2.0);
        let sure = record(1.0, 3);
        let candidates = [Candidate { most: 3, record: &sure }];
        assert_eq!(choose(1, &candidates, &costs), Some(vec![3]));
        // the first time the proposer took compiled kernels: not used
        costs.proposed(300.0, 3, 1);
        assert_eq!(choose(1, &candidates, &costs), Some(vec![3]));
        // 30 ms for each token: not worth asking
        costs.proposed(90.0, 3, 1);
        assert_eq!(choose(1, &candidates, &costs), Some(vec![0]));
        // measured for two sequences and not for three: as for two
        assert_eq!(costs.proposing(1), 30.0);
        assert_eq!(costs.proposing(2), 30.0);
        measure(&mut costs.proposer, 2, 1.0, 1000);
        assert_eq!(costs.proposing(3), 1.0);
    }
}
