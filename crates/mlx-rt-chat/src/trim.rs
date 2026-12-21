//! A conversation longer than the context: which of its oldest turns to leave out.
//!
//! One way of cutting: the system messages at the start stay, the last turn stays, and whole
//! turns go from the oldest on. A turn is a user message with the answers and tool messages after
//! it.
//!
//! The cut holds still. If a little more went with every new message, what follows the system
//! prompt would differ from request to request and a cache of the prompt's start would never be
//! resumed from. So what is cut is a whole number of blocks, a block being a quarter of the
//! limit: the cut moves once each time the conversation has grown by a block.
use std::collections::HashMap;

/// The messages kept.
#[derive(Debug, PartialEq)]
pub struct Fit {
    /// Where the messages kept are in the list given
    pub kept: Vec<usize>,
    /// The prompt of the messages kept
    pub prompt: Vec<u32>,
    /// How many messages were left out
    pub dropped: usize,
}

/// Why nothing fits.
#[derive(Debug, PartialEq)]
pub enum Unfit {
    /// The system messages and the last turn alone are over the limit: the tokens of that prompt
    TooLong(usize),
    /// The messages kept do not make a prompt: what `tokenize` said
    Render(String),
}

/// The turns of a conversation to keep under `limit` tokens. `roles` are the roles of its
/// messages (`system`, `user`, and others), `prompt` is how many tokens all of them make, and
/// `tokenize` gives the prompt of some of them, named by their places in `roles`. `None` when
/// nothing has to go: the prompt is within the limit, or the limit is 0, which is none.
pub fn fit(
    roles: &[&str],
    prompt: usize,
    limit: usize,
    mut tokenize: impl FnMut(&[usize]) -> Result<Vec<u32>, String>,
) -> Result<Option<Fit>, Unfit> {
    if limit == 0 || prompt <= limit {
        return Ok(None);
    }
    // where each turn starts: the first message after the system messages, and every user
    // message after it
    let system = roles.iter().take_while(|role| **role == "system").count();
    let starts: Vec<usize> = (system..roles.len()).filter(|&i| i == system || roles[i] == "user").collect();
    if starts.len() < 2 {
        return Err(Unfit::TooLong(prompt));
    }
    let kept = |turn: usize| -> Vec<usize> { (0..system).chain(starts[turn]..roles.len()).collect() };
    let mut known: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut count = |turn: usize| -> Result<usize, Unfit> {
        if let Some(tokens) = known.get(&turn) {
            return Ok(tokens.len());
        }
        let tokens = tokenize(&kept(turn)).map_err(Unfit::Render)?;
        let n = tokens.len();
        known.insert(turn, tokens);
        Ok(n)
    };
    let last = starts.len() - 1;
    // the first turn from which what is kept is `enough` (the more goes, the sooner it is);
    // `None` when it never is
    let mut first = |enough: &dyn Fn(usize) -> bool| -> Result<Option<usize>, Unfit> {
        if !enough(count(last)?) {
            return Ok(None);
        }
        let (mut low, mut high) = (1, last);
        while low < high {
            let mid = (low + high) / 2;
            if enough(count(mid)?) {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        Ok(Some(low))
    };
    let size = (limit / 4).max(1);
    let need = (prompt - limit).div_ceil(size) * size;
    // whole blocks first; when the last turn is too long for that, whatever fits
    let turn = match first(&|left| prompt.saturating_sub(left) >= need)? {
        Some(turn) => turn,
        None => match first(&|left| left <= limit)? {
            Some(turn) => turn,
            None => return Err(Unfit::TooLong(count(last)?)),
        },
    };
    count(turn)?;
    let prompt = known.remove(&turn).unwrap_or_default();
    Ok(Some(Fit { kept: kept(turn), prompt, dropped: starts[turn] - system }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A system message of 10 tokens, then messages of 10 tokens each.
    fn talk(turns: usize) -> Vec<&'static str> {
        let mut roles = vec!["system"];
        for _ in 0..turns {
            roles.extend(["user", "assistant"]);
        }
        roles.push("user");
        roles
    }

    fn tokens(kept: &[usize]) -> Result<Vec<u32>, String> {
        Ok(vec![0; kept.len() * 10])
    }

    #[test]
    fn whole_turns_go_and_the_cut_moves_a_block_at_a_time() {
        assert_eq!(fit(&talk(3), 80, 200, tokens), Ok(None));
        assert_eq!(fit(&talk(30), 620, 0, tokens), Ok(None));
        // a limit of 200, blocks of 50: 20 over takes a whole block, which is three turns (60)
        let got = fit(&talk(10), 220, 200, tokens).unwrap().unwrap();
        assert_eq!((got.dropped, got.prompt.len()), (6, 160));
        assert_eq!(got.kept[..3], [0, 7, 8]);
        // one turn more: the cut stays
        let got = fit(&talk(11), 240, 200, tokens).unwrap().unwrap();
        assert_eq!((got.dropped, got.prompt.len()), (6, 180));
        // and one more: what is over has passed a block, and the cut moves once
        let got = fit(&talk(12), 260, 200, tokens).unwrap().unwrap();
        assert_eq!((got.dropped, got.prompt.len()), (10, 160));
    }

    #[test]
    fn the_system_messages_and_the_last_turn_always_stay() {
        assert_eq!(fit(&talk(3), 80, 15, tokens), Err(Unfit::TooLong(20)));
        assert_eq!(fit(&["system", "user"], 20, 15, tokens), Err(Unfit::TooLong(20)));
        // no whole block can go: whatever fits
        let got = fit(&talk(1), 40, 38, |kept| Ok(vec![0; if kept.len() == 2 { 38 } else { 40 }])).unwrap().unwrap();
        assert_eq!((got.dropped, got.prompt.len()), (2, 38));
        // a prompt that cannot be made is said so
        assert_eq!(fit(&talk(3), 80, 60, |_| Err("no template".into())), Err(Unfit::Render("no template".into())));
    }
}
