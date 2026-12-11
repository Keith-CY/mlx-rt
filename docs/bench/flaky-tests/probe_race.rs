//! What the serve tests did at their start, without a server: threads that each pick a free port
//! on the loopback address, give it up and start a child process (a stand-in for the server,
//! which takes the port only later). Counts the ports that cannot be listened on again while the
//! children run: a port some other thread's child kept, by holding the listening socket it
//! inherited.
//!
//!   probe-race <rounds> <threads> [locked]
//!
//! With `locked`, sockets are made under a read lock and children started under the write lock.
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::{Arc, Barrier, RwLock};

static LOCK: RwLock<()> = RwLock::new(());

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rounds: usize = args.get(1).map_or(1000, |a| a.parse().unwrap());
    let threads: usize = args.get(2).map_or(3, |a| a.parse().unwrap());
    let locked = args.get(3).is_some_and(|a| a == "locked");
    let (mut kept, mut ports) = (0, 0);
    for _ in 0..rounds {
        let barrier = Arc::new(Barrier::new(threads));
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    let port = {
                        let _shared = locked.then(|| LOCK.read().unwrap());
                        TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
                    };
                    let child = {
                        let _alone = locked.then(|| LOCK.write().unwrap());
                        Command::new("/bin/sleep").arg("0.3").stdin(Stdio::null()).spawn().unwrap()
                    };
                    (port, child)
                })
            })
            .collect();
        let started: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        // every child runs now: is each port free to listen on again, as the server would?
        for (port, _) in &started {
            ports += 1;
            if TcpListener::bind(("127.0.0.1", *port)).is_err() {
                kept += 1;
            }
        }
        for (_, mut child) in started {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    println!("{} rounds of {threads} threads{}: {kept} of {ports} ports kept by another thread's child", rounds, if locked { ", locked" } else { "" });
}
