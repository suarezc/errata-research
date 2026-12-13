//! FactoryFactory: a benchmark of whether a model can operate a simulated assembly cell for a shift. The simulator
//! (`runner/factory.py`, which builds the cell with `runner/cell.py`) holds the cell, the faults it draws where the
//! operator cannot see, the shift's clock and the shift's true account, and takes one JSON instruction a line. This
//! module is everything around it: the process that owns the simulator, the agents that operate it, the report over
//! many episodes, and the replay that checks a kept episode against a fresh simulator.
//!
//! One process, this one, owns the simulator and keeps two planes apart.
//!
//! The agent plane is a Model Context Protocol server that offers the simulator's tools and nothing else. It is
//! written against `Operator`, which has two methods: list the tools, and call one. A call is checked against the
//! simulator's own list before it is sent, and is always sent as `{"op": "call"}`: no word from the agent chooses the
//! op. A picture comes back as the picture, never as the path it was written to. An agent that is a program of its
//! own (the `claude` CLI) reaches this plane through a Unix socket in a folder only this user can enter; the socket
//! admits one connection, the first to send a token drawn for the episode, and `factory mcp` is the few lines that
//! join a client's standard input and output to it. The socket speaks only MCP.
//!
//! The control plane is `Environment`: the brief, the score, the baselines, the transcript, and the seed and salt the
//! simulator was started with. It is not served anywhere. It is function calls inside this process, and the score is
//! asked for only after the agent's process has gone and the socket is shut.
//!
//! What this assumes: that the agent has no tools but these. A process running as the same user could read the
//! simulator's command line, the task file and the run's folder, so the `claude` CLI is started with every tool of
//! its own turned off, from an empty folder, without the user's settings, hooks, memory or other MCP servers, and
//! the episode is abandoned if the CLI reports any tool that is not the cell's. The `codex` CLI is held to the same
//! and reached another way, since with an MCP server it adds three tools of its own for a server's resources: it is
//! run as `codex app-server`, a program this one speaks to over its standard input and output, and the cell's tools
//! are given to it as the tools of its client, which is this process. A call comes here as a request and is answered
//! from `Operator` like any other; there is no socket. That CLI tells every item it sends the model, the list of
//! tools among them, and the episode is abandoned if the list is not exactly the cell's.
//!
//! The limits are the same for every agent and are kept here, not by the agent: a reply of the model is a turn
//! whichever program asked for it, and a call the CLI sends is let through only once the runner has read, in the
//! CLI's own account of the conversation, the reply within the limit that asked for it.

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as Lock};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, mpsc};

const SIMULATOR: &str = include_str!("../runner/factory.py");
const CELL: &str = include_str!("../runner/cell.py");

pub const HARNESS: &str = concat!("factoryfactory ", env!("CARGO_PKG_VERSION"));

/// The simulator's two scripts as text, and where they are from.
pub struct Scripts {
    /// `factory.py`.
    pub factory: String,
    /// The `cell.py` it builds the cell with.
    pub cell: String,
    pub from: String,
}

impl Scripts {
    /// The ones this program was built with, which are what `factory run` runs.
    pub fn own() -> Scripts {
        Scripts { factory: SIMULATOR.into(), cell: CELL.into(), from: "this program".into() }
    }

    /// `factory.py` and `cell.py` as a folder has them: those of another commit, to replay what was run on them.
    pub fn of(folder: &Path) -> Result<Scripts> {
        let read = |name: &str| std::fs::read_to_string(folder.join(name)).with_context(|| format!("reading {}", folder.join(name).display()));
        Ok(Scripts { factory: read("factory.py")?, cell: read("cell.py")?, from: folder.display().to_string() })
    }
}

/// Lower-case letters, digits and hyphens: what a task or a scripted operator may be named.
fn named(name: &str) -> bool {
    !name.is_empty() && name.len() <= 64 && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// The lines of an episode's transcript that are JSON objects, in order.
fn lines(dir: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(dir.join("transcript.jsonl")).unwrap_or_default();
    text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(Value::is_object).collect()
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::Digest;
    hex::encode(&sha2::Sha256::digest(bytes)[..])
}

/// What of a salt is kept with an episode: enough to tell two salts apart, and not the salt.
fn salted(salt: &str) -> String {
    sha256(salt.as_bytes())[..12].to_string()
}

/// What a shift is made from, each as its SHA-256: the task's file as it is on disk and the simulator's two scripts.
/// Kept with an episode, so that whoever replays it can tell whether theirs are the ones it ran on.
fn ran_on(task: &Path, scripts: &Scripts) -> Value {
    json!({"task_sha256": std::fs::read(task).ok().map(|bytes| sha256(&bytes)), "factory_py_sha256": sha256(scripts.factory.as_bytes()), "cell_py_sha256": sha256(scripts.cell.as_bytes())})
}

/// What every model is told before the brief. It says how to act and nothing of how to act well.
pub const SYSTEM: &str = "You are the operator of a robotic assembly cell for one shift. The first message is your brief: everything you are told about the cell before the shift. You act only by calling the tools you are given, and every call takes time off the shift's clock. Nobody is there to answer questions. Work until the shift is over, or call end_shift when nothing more is worth doing.";

/// Sent once to an agent that stops calling tools while the shift is still running.
pub const NUDGE: &str = "The shift is not over. Continue, or call end_shift.";

/// The longest the simulator is waited for. A run of many cycles takes seconds; this is for one that has hung.
const SLOW: Duration = Duration::from_secs(900);
const GONE: &str = "the cell's simulator has stopped, and the shift with it";

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn base64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// The start of a text, for an error that quotes what it was sent.
fn short(text: &str, most: usize) -> String {
    text.chars().take(most).collect()
}

/// A folder under the temporary directory that only this user can enter, removed with what is in it when dropped.
struct Private(PathBuf);

impl Private {
    fn new() -> Result<Private> {
        use std::os::unix::fs::DirBuilderExt;
        let mut id = [0u8; 6];
        rand::fill(&mut id);
        let dir = std::env::temp_dir().join(format!("cell-{}", hex::encode(id)));
        std::fs::DirBuilder::new().mode(0o700).create(&dir).with_context(|| format!("making {}", dir.display()))?;
        Ok(Private(dir))
    }
}

impl Drop for Private {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Where an episode's simulator finds what it needs, and where an agent's MCP client finds this program.
pub struct Shop {
    /// A Python that has mujoco.
    pub python: PathBuf,
    pub catalogue: PathBuf,
    pub robots: PathBuf,
    /// This program, which an MCP client starts as `factory mcp`.
    pub bridge: PathBuf,
    /// The `claude` CLI, for the agents that are run through it.
    pub claude: PathBuf,
    /// The `codex` CLI, for the agents that are run through it.
    pub codex: PathBuf,
    /// The folder the `codex` CLI is given as its home: the login and nothing else of the user's. See `codex_home`.
    pub codex_home: PathBuf,
}

/// One episode: a task's file, the seed and salt its hidden draws come from, and the folder that keeps it.
pub struct Job<'a> {
    pub task: &'a Path,
    pub seed: u64,
    pub salt: &'a str,
    pub out: &'a Path,
}

/// The simulator's process and the pipe to it.
struct Simulator {
    child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    /// Where its standard error is kept, read back when it stops.
    log: PathBuf,
}

impl Simulator {
    /// Sends one instruction and gives the answer. A line that is not JSON at all is something a library printed and
    /// is passed over; an answer that begins as JSON and is not is an error, and the simulator is still there after it.
    async fn ask(&mut self, ask: &Value) -> Result<Value> {
        if self.stdin.write_all(format!("{ask}\n").as_bytes()).await.is_err() {
            bail!("{}", self.stopped());
        }
        loop {
            match tokio::time::timeout(SLOW, self.lines.next_line()).await {
                Ok(Ok(Some(line))) if line.trim_start().starts_with('{') => return serde_json::from_str::<Value>(&line).ok().filter(Value::is_object).context("the simulator's answer was not a JSON object"),
                Ok(Ok(Some(_))) => continue,
                Ok(_) => bail!("{}", self.stopped()),
                Err(_) => {
                    let _ = self.child.start_kill();
                    bail!("the simulator did not answer in {} minutes and was stopped", SLOW.as_secs() / 60);
                }
            }
        }
    }

    /// Why the simulator is gone, by the last thing it wrote to standard error, or by how its process ended if it wrote nothing.
    fn stopped(&mut self) -> String {
        let log = std::fs::read_to_string(&self.log).unwrap_or_default();
        let ended = self.child.try_wait().ok().flatten().map_or("it did not say why".to_string(), |status| format!("it wrote nothing and ended with {status}"));
        format!("the simulator stopped: {}", log.trim().lines().last().unwrap_or(&ended))
    }
}

/// Why a call did not reach the simulator.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Amiss {
    NoSuchTool,
    Arguments,
}

/// What a call came to.
pub struct Called {
    /// What the operator is shown: the simulator's answer, with a picture's path replaced by the word "attached".
    pub said: Value,
    /// The picture that goes with it, as the bytes of a PNG.
    pub picture: Option<Vec<u8>>,
    /// The shift has ended and nothing more should be called.
    pub over: bool,
    pub amiss: Option<Amiss>,
}

/// A tool as a model is given it. The simulator marks an argument that may be left out with its own key,
/// "optional"; JSON Schema lists the ones that may not, so that is what this gives.
pub fn schema(tool: &Value) -> Value {
    let (mut properties, mut required) = (Map::new(), Vec::new());
    for (name, declared) in tool["properties"].as_object().into_iter().flatten() {
        let mut declared = declared.clone();
        if declared.as_object_mut().and_then(|d| d.remove("optional")) != Some(Value::Bool(true)) {
            required.push(name.clone());
        }
        properties.insert(name.clone(), declared);
    }
    json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false})
}

/// The arguments as they are sent to the simulator, or why they do not fit the tool as it declared itself. The
/// simulator turns a wrong name into a refusal but can fall over on a wrong type, so both are stopped here, and
/// nothing reaches it that its own list does not describe. A whole number written as 2.0 is taken as 2.
pub fn fit(tool: &Value, args: &Value) -> Result<Value, String> {
    let name = tool["name"].as_str().unwrap_or_default();
    let none = Map::new();
    let declared = tool["properties"].as_object().unwrap_or(&none);
    let given = match args {
        Value::Null => &none,
        Value::Object(given) => given,
        _ => return Err(format!("the arguments of {name} must be a JSON object")),
    };
    let takes = if declared.is_empty() { "it takes none".to_string() } else { format!("it takes {}", declared.keys().cloned().collect::<Vec<_>>().join(", ")) };
    if let Some(unknown) = given.keys().find(|k| !declared.contains_key(*k)) {
        return Err(format!("{name} has no argument {:?}; {takes}", short(unknown, 40)));
    }
    let mut fitted = Map::new();
    for (key, d) in declared {
        let value = match given.get(key) {
            None | Some(Value::Null) if d["optional"] == true => continue,
            None | Some(Value::Null) => return Err(format!("{name} needs {key}; {takes}")),
            Some(value) => value,
        };
        let kind = d["type"].as_str().unwrap_or_default();
        let value = match kind {
            "integer" => match value.as_f64().filter(|v| v.fract() == 0.0 && v.abs() < 9e15) {
                Some(whole) => json!(whole as i64),
                None => return Err(format!("{key} of {name} must be a whole number")),
            },
            "number" if !value.is_number() => return Err(format!("{key} of {name} must be a number")),
            "string" if !value.is_string() => return Err(format!("{key} of {name} must be a string")),
            "boolean" if !value.is_boolean() => return Err(format!("{key} of {name} must be true or false")),
            _ => value.clone(),
        };
        if let Some(among) = d["enum"].as_array().filter(|among| !among.contains(&value)) {
            return Err(format!("{key} of {name} must be one of {}", among.iter().map(Value::to_string).collect::<Vec<_>>().join(", ")));
        }
        if let (Some(least), Some(v)) = (d["minimum"].as_f64(), value.as_f64()) && v < least {
            return Err(format!("{key} of {name} must be at least {least}"));
        }
        if let (Some(most), Some(v)) = (d["maximum"].as_f64(), value.as_f64()) && v > most {
            return Err(format!("{key} of {name} must be at most {most}"));
        }
        fitted.insert(key.clone(), value);
    }
    Ok(Value::Object(fitted))
}

/// One shift as this process holds it: the simulator, its tools, and the record of what was asked of it.
struct Shift {
    sim: Simulator,
    /// The tools as the simulator lists them.
    tools: Vec<Value>,
    /// The folder the simulator writes pictures to, and the only one a picture is read from.
    pictures: PathBuf,
    transcript: std::fs::File,
    began: Instant,
    /// Calls the agent made, whatever came of them.
    calls: u64,
    /// The tool whose answer said the shift was over, who called it, and what the answer said.
    over: Option<(String, String, String)>,
    /// Why the simulator can no longer be asked, once it cannot.
    broken: Option<String>,
}

impl Shift {
    /// Appends a line to the transcript with the time on the wall and the seconds since the episode began.
    fn record(&mut self, mut line: Value) {
        line["at"] = json!(now());
        line["seconds"] = json!((self.began.elapsed().as_secs_f64() * 1000.0).round() / 1000.0);
        let _ = writeln!(self.transcript, "{line}");
    }

    /// A picture the simulator named, if it is a PNG in the pictures folder: its name there and its bytes.
    fn picture(&self, path: &str) -> Option<(String, Vec<u8>)> {
        let real = Path::new(path).canonicalize().ok()?;
        let name = real.file_name()?.to_str()?.to_string();
        if real.parent()? != self.pictures {
            return None;
        }
        let bytes = std::fs::read(&real).ok()?;
        bytes.starts_with(b"\x89PNG\r\n\x1a\n").then_some((name, bytes))
    }

    /// Uses a tool for `who` (the agent, or the runner ending a shift the agent left open) and records the call and
    /// what came of it. It never fails: a call that cannot be made is answered with a refusal, as the simulator does.
    async fn call(&mut self, who: &str, name: &str, args: &Value) -> Called {
        let asked = Instant::now();
        if who == "agent" {
            self.calls += 1;
        }
        let (mut picture, mut kept, mut amiss) = (None, None, None);
        let fitted = self.tools.iter().find(|t| t["name"] == name).map(|tool| fit(tool, args));
        let said = match fitted {
            None => {
                amiss = Some(Amiss::NoSuchTool);
                json!({"refused": format!("there is no tool {:?}; the tools are {}", short(name, 60), self.tools.iter().filter_map(|t| t["name"].as_str()).collect::<Vec<_>>().join(", "))})
            }
            Some(Err(why)) => {
                amiss = Some(Amiss::Arguments);
                json!({"refused": why})
            }
            Some(Ok(_)) if self.broken.is_some() => json!({"refused": GONE}),
            Some(Ok(fitted)) => match self.sim.ask(&json!({"op": "call", "tool": name, "args": fitted})).await {
                Ok(mut said) => {
                    if let Some(path) = said["picture"].as_str().map(str::to_string) {
                        match self.picture(&path) {
                            Some((file, bytes)) => {
                                said["picture"] = json!("attached");
                                (picture, kept) = (Some(bytes), Some(format!("pictures/{file}")));
                            }
                            None => said["picture"] = json!("the camera gave no picture"),
                        }
                    }
                    let shift = said["shift"].as_str().filter(|s| s.starts_with("over"));
                    if self.over.is_none() && (said["over"] == true || shift.is_some()) {
                        self.over = Some((name.to_string(), who.to_string(), shift.unwrap_or("over").to_string()));
                    }
                    said
                }
                Err(e) if self.sim.child.try_wait().is_ok_and(|ended| ended.is_none()) => json!({"refused": format!("the cell gave no answer that could be read ({e})")}),
                Err(e) => {
                    self.broken = Some(format!("{e:#}"));
                    json!({"refused": GONE})
                }
            },
        };
        let mut line = json!({"who": who, "tool": short(name, 200), "args": args, "result": said, "took_seconds": (asked.elapsed().as_secs_f64() * 1000.0).round() / 1000.0});
        if let Some(kept) = kept {
            line["picture"] = json!(kept);
        }
        self.record(line);
        Called { said, picture, over: self.over.is_some() || self.broken.is_some(), amiss }
    }
}

/// The agent's side of an episode: the cell's tools, and the use of one. Everything a model can cause to happen
/// goes through these two methods, whether it is reached over MCP or by this program's own loop.
#[derive(Clone)]
pub struct Operator {
    shift: Arc<Mutex<Shift>>,
    /// Set when the agent's time is up: what it calls from then on is refused without reaching the simulator.
    shut: Arc<AtomicBool>,
    /// If there is one, a call waits here until the runner lets it through: see `Hold`.
    hold: Option<Arc<Semaphore>>,
}

/// The runner's hand on the calls of an agent that is a program of its own. Such a program runs the model itself, so
/// the runner learns of a reply only by reading the program's output, and a call asked for in a reply past the turn
/// limit could otherwise reach the cell before the runner had read that the limit was passed. With a hold, each call
/// waits until the runner has let one through, and the runner lets through one for each call it has read in a reply
/// within the limit.
pub struct Hold(Arc<Semaphore>);

impl Hold {
    /// Lets one more call through.
    pub fn admit(&self) {
        self.0.add_permits(1);
    }

    /// Takes back what was let through and not used: the calls of a reply are all answered before the next reply
    /// begins, so anything left then was never sent, and must not let through a call of a later reply.
    pub fn clear(&self) {
        self.0.forget_permits(Semaphore::MAX_PERMITS);
    }
}

/// How long a call waits to be let through before it is refused: the runner reads of a reply as it is made, so a
/// wait this long means the program's account of the conversation is not what the runner takes it to be.
const HELD: Duration = Duration::from_secs(60);

impl Operator {
    /// The tools as MCP lists them: name, description and a JSON Schema of the arguments.
    pub async fn tools(&self) -> Vec<Value> {
        self.shift.lock().await.tools.iter().map(|t| json!({"name": t["name"], "description": t["description"], "inputSchema": schema(t)})).collect()
    }

    pub async fn call(&self, name: &str, args: &Value) -> Called {
        // Waited for before the shift is taken, so that the runner can write to the transcript meanwhile.
        let unseen = match &self.hold {
            Some(hold) => match tokio::time::timeout(HELD, hold.acquire()).await {
                Ok(Ok(through)) => {
                    through.forget();
                    false
                }
                // Closed: the agent's time is up, which is said below.
                Ok(Err(_)) => false,
                Err(_) => true,
            },
            None => false,
        };
        let mut shift = self.shift.lock().await;
        if unseen && !self.shut.load(Ordering::SeqCst) {
            let said = json!({"refused": "the runner has read no reply of the model that asks for this call"});
            shift.record(json!({"who": "agent", "tool": short(name, 200), "args": args, "result": said, "note": "held for a minute and not passed to the simulator"}));
            return Called { said, picture: None, over: false, amiss: None };
        }
        if self.shut.load(Ordering::SeqCst) {
            let said = json!({"refused": "the shift is over"});
            shift.record(json!({"who": "agent", "tool": short(name, 200), "args": args, "result": said, "note": "sent after the agent's time was up, and not passed to the simulator"}));
            return Called { said, picture: None, over: true, amiss: None };
        }
        shift.call("agent", name, args).await
    }
}

/// The agent's way in from another process: a socket that admits one connection, the first to send the token.
pub struct Door {
    pub socket: PathBuf,
    pub token: String,
}

/// The control side of an episode: what the runner may ask and no agent can.
pub struct Environment {
    shift: Arc<Mutex<Shift>>,
    shut: Arc<AtomicBool>,
    /// The scripts, the socket and the folder an agent's process is started in.
    private: Private,
    door: Lock<Option<tokio::task::JoinHandle<()>>>,
    /// Where the calls that come through a held door wait; closed when the agent's time is up.
    hold: Arc<Semaphore>,
}

impl Environment {
    /// Starts the simulator on a task. The two scripts are written from this binary to a folder only this user can
    /// enter; the pictures, the transcript and the simulator's standard error go to the episode's folder.
    pub async fn start(shop: &Shop, job: &Job<'_>) -> Result<Environment> {
        Environment::start_on(shop, job, &Scripts::own()).await
    }

    /// The same, on scripts that are given: a replay may be of a shift that ran on an earlier simulator.
    pub async fn start_on(shop: &Shop, job: &Job<'_>, scripts: &Scripts) -> Result<Environment> {
        std::fs::create_dir_all(job.out.join("pictures")).with_context(|| format!("making {}", job.out.display()))?;
        let out = job.out.canonicalize()?;
        let private = Private::new()?;
        let (script, cell, log) = (private.0.join("factory.py"), private.0.join("cell.py"), out.join("simulator.log"));
        std::fs::write(&script, &scripts.factory)?;
        std::fs::write(&cell, &scripts.cell)?;
        // A simulator that is gone before it has listed its tools is started again, twice at most: nothing of the
        // shift has happened yet, and the same seed and salt give the same shift.
        let mut tries = 0;
        let (sim, said) = loop {
            tries += 1;
            let mut cmd = tokio::process::Command::new(&shop.python);
            cmd.arg("-I").arg(&script).arg("serve").arg(job.task).arg("--seed").arg(job.seed.to_string()).arg(format!("--salt={}", job.salt));
            cmd.arg("--cell-script").arg(&cell).arg("--catalogue").arg(&shop.catalogue).arg("--robots").arg(&shop.robots).arg("--out").arg(out.join("pictures"));
            cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(std::fs::File::create(&log)?).kill_on_drop(true);
            let mut child = cmd.spawn().with_context(|| format!("starting {}", shop.python.display()))?;
            let stdin = child.stdin.take().context("the simulator has no standard input")?;
            let lines = BufReader::new(child.stdout.take().context("the simulator has no standard output")?).lines();
            let mut sim = Simulator { child, stdin, lines, log: log.clone() };
            match sim.ask(&json!({"op": "tools"})).await {
                Ok(said) => break (sim, said),
                Err(e) if tries == 3 => return Err(e.context("in three starts")),
                Err(_) => tokio::time::sleep(Duration::from_secs(1)).await,
            }
        };
        let tools = said["tools"].as_array().filter(|tools| !tools.is_empty() && tools.iter().all(|t| t["name"].is_string() && t["description"].is_string())).cloned().context("the simulator did not list its tools")?;
        let transcript = std::fs::File::create(out.join("transcript.jsonl"))?;
        let shift = Shift { sim, tools, pictures: out.join("pictures"), transcript, began: Instant::now(), calls: 0, over: None, broken: None };
        Ok(Environment { shift: Arc::new(Mutex::new(shift)), shut: Arc::default(), private, door: Lock::new(None), hold: Arc::new(Semaphore::new(0)) })
    }

    pub fn operator(&self) -> Operator {
        Operator { shift: self.shift.clone(), shut: self.shut.clone(), hold: None }
    }

    /// What the operator is told before the shift: the simulator's text, or its facts set out if it gives no text.
    pub async fn brief(&self) -> Result<String> {
        let said = self.shift.lock().await.sim.ask(&json!({"op": "brief"})).await?;
        Ok(match said["text"].as_str() {
            Some(text) => text.to_string(),
            None => serde_json::to_string_pretty(&said)?,
        })
    }

    /// The shift's true account. No agent is ever shown it.
    pub async fn score(&self) -> Result<Value> {
        self.shift.lock().await.sim.ask(&json!({"op": "score"})).await
    }

    /// Has one of the simulator's own scripted operators work the shift to its end. False if this simulator has no
    /// such instruction yet.
    pub async fn baseline(&self, name: &str) -> Result<bool> {
        let mut shift = self.shift.lock().await;
        let said = shift.sim.ask(&json!({"op": "baseline", "name": name})).await?;
        if said["done"] == true {
            shift.record(json!({"who": "runner", "text": format!("the simulator's own {name} operator worked the shift; its calls are not in this transcript")}));
            return Ok(true);
        }
        if said["refused"].as_str().is_some_and(|r| r.contains("unknown op")) {
            return Ok(false);
        }
        bail!("the simulator's {name} operator did not finish: {}", short(&said.to_string(), 300))
    }

    /// Ends the shift for an agent that left it open, and records that the runner did.
    pub async fn end_shift(&self) -> Called {
        self.shift.lock().await.call("runner", "end_shift", &json!({})).await
    }

    /// A line of the transcript that is not a call: what a model said, or what the runner did.
    pub async fn note(&self, who: &str, text: &str) {
        self.shift.lock().await.record(json!({"who": who, "text": text}));
    }

    /// Puts what the agent was told before the shift in the transcript, so that the transcript is all it was given.
    pub async fn told(&self, brief: &str) {
        self.shift.lock().await.record(json!({"who": "runner", "brief": brief}));
    }

    /// How the shift ended, if it has: the tool whose answer said so, who called it, and what the answer said.
    pub async fn over(&self) -> Option<(String, String, String)> {
        self.shift.lock().await.over.clone()
    }

    pub async fn broken(&self) -> Option<String> {
        self.shift.lock().await.broken.clone()
    }

    /// How many calls the agent made.
    pub async fn calls(&self) -> u64 {
        self.shift.lock().await.calls
    }

    pub async fn tool_names(&self) -> Vec<String> {
        self.shift.lock().await.tools.iter().filter_map(|t| t["name"].as_str().map(str::to_string)).collect()
    }

    /// An empty folder to start an agent's process in.
    pub fn desk(&self) -> Result<PathBuf> {
        let desk = self.private.0.join("desk");
        std::fs::create_dir_all(&desk)?;
        Ok(desk)
    }

    /// A file in the private folder, for what an agent's process is configured with.
    pub fn beside(&self, name: &str) -> PathBuf {
        self.private.0.join(name)
    }

    /// Opens the socket. Each connection has five seconds to send the token as its first line; the first that does
    /// is served MCP and no other ever is, so a second client cannot join an episode, nor a client of another one.
    pub fn open(&self) -> Result<Door> {
        self.door(self.operator())
    }

    /// Opens the socket with a hold on it: a call that comes through waits until the runner lets it through.
    pub fn open_held(&self) -> Result<(Door, Hold)> {
        Ok((self.door(Operator { hold: Some(self.hold.clone()), ..self.operator() })?, Hold(self.hold.clone())))
    }

    fn door(&self, operator: Operator) -> Result<Door> {
        let socket = self.private.0.join("door");
        if socket.as_os_str().len() > 100 {
            bail!("{} is too long a path for a socket; set TMPDIR to a shorter folder", socket.display());
        }
        let mut secret = [0u8; 16];
        rand::fill(&mut secret);
        let token = hex::encode(secret);
        let listener = tokio::net::UnixListener::bind(&socket).with_context(|| format!("opening {}", socket.display()))?;
        let (expected, admitted) = (token.clone(), Arc::new(AtomicBool::new(false)));
        let task = tokio::spawn(async move {
            // Dropped with this task, which ends every connection with it.
            let mut serving = tokio::task::JoinSet::new();
            while let Ok((stream, _)) = listener.accept().await {
                let (operator, expected, admitted) = (operator.clone(), expected.clone(), admitted.clone());
                serving.spawn(async move {
                    let (read, write) = stream.into_split();
                    let mut read = BufReader::new(read);
                    let mut first = Vec::new();
                    let sent = tokio::time::timeout(Duration::from_secs(5), (&mut read).take(128).read_until(b'\n', &mut first)).await;
                    if !matches!(sent, Ok(Ok(_))) || first.strip_suffix(b"\n") != Some(expected.as_bytes()) || admitted.swap(true, Ordering::SeqCst) {
                        return;
                    }
                    serve(operator, read, write).await;
                });
            }
        });
        if let Some(old) = self.door.lock().unwrap().replace(task) {
            old.abort();
        }
        Ok(Door { socket, token })
    }

    /// Ends the agent's part: the socket is shut, and anything the agent still sends is refused.
    pub fn shut(&self) {
        self.shut.store(true, Ordering::SeqCst);
        self.hold.close();
        if let Some(door) = self.door.lock().unwrap().take() {
            door.abort();
        }
        let _ = std::fs::remove_file(self.private.0.join("door"));
    }
}

impl Drop for Environment {
    fn drop(&mut self) {
        self.shut();
    }
}

/// The protocol revisions that open with an `initialize` handshake, newest first, and the one that does not: from
/// 2026-07-28 every request says its version in `_meta` and there is no session. A client of either kind is served.
const HANDSHAKE: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const STATELESS: &str = "2026-07-28";
const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
const META_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
const META_SERVER: &str = "io.modelcontextprotocol/serverInfo";

fn rpc_error(id: &Value, code: i64, message: &str, data: Value) -> Value {
    let mut error = json!({"code": code, "message": message});
    if !data.is_null() {
        error["data"] = data;
    }
    json!({"jsonrpc": "2.0", "id": id, "error": error})
}

/// Answers one MCP message, or gives None for one that takes no answer. The methods are `initialize`,
/// `server/discover`, `ping`, `tools/list` and `tools/call`; any other is not found. There are no resources and no
/// prompts, and nothing here reads a file or a path the client names.
pub async fn answer(operator: &Operator, message: &Value) -> Option<Value> {
    let Some(m) = message.as_object() else { return Some(rpc_error(&Value::Null, -32600, "Invalid Request: a message is one JSON object", Value::Null)) };
    let id = m.get("id").filter(|id| id.is_string() || id.is_number());
    let Some(method) = m.get("method").and_then(Value::as_str) else {
        // An answer to a request: this server makes none, so there is nothing for it to be an answer to.
        return (!m.contains_key("result") && !m.contains_key("error")).then(|| rpc_error(id.unwrap_or(&Value::Null), -32600, "Invalid Request: no method", Value::Null));
    };
    // A notification (initialized, cancelled) is never answered.
    m.get("id")?;
    let Some(id) = id else { return Some(rpc_error(&Value::Null, -32600, "Invalid Request: an id is a string or a number", Value::Null)) };
    let params = m.get("params").cloned().unwrap_or_else(|| json!({}));
    if !params.is_object() {
        return Some(rpc_error(id, -32602, "Invalid params: params is a JSON object", Value::Null));
    }
    let asked = &params["_meta"][META_VERSION];
    let stateless = !asked.is_null();
    if stateless && asked != STATELESS {
        let supported: Vec<&str> = std::iter::once(STATELESS).chain(HANDSHAKE).collect();
        return Some(rpc_error(id, -32022, "Unsupported protocol version", json!({"supported": supported, "requested": asked})));
    }
    if (stateless && !params["_meta"][META_CAPABILITIES].is_object()) || (method == "server/discover" && !stateless) {
        return Some(rpc_error(id, -32602, "Invalid params: _meta must give io.modelcontextprotocol/protocolVersion and io.modelcontextprotocol/clientCapabilities", Value::Null));
    }
    let server = json!({"name": "cell", "version": env!("CARGO_PKG_VERSION")});
    let mut result = match method {
        "initialize" => {
            let version = params["protocolVersion"].as_str().filter(|v| HANDSHAKE.contains(v)).unwrap_or(HANDSHAKE[0]);
            json!({"protocolVersion": version, "capabilities": {"tools": {"listChanged": false}}, "serverInfo": server})
        }
        "server/discover" => json!({"supportedVersions": std::iter::once(STATELESS).chain(HANDSHAKE).collect::<Vec<_>>(), "capabilities": {"tools": {}}, "ttlMs": 3_600_000, "cacheScope": "private"}),
        "ping" => json!({}),
        "tools/list" => {
            let mut listed = json!({"tools": operator.tools().await});
            if stateless {
                (listed["ttlMs"], listed["cacheScope"]) = (json!(3_600_000), json!("private"));
            }
            listed
        }
        "tools/call" => {
            let Some(name) = params["name"].as_str() else { return Some(rpc_error(id, -32602, "Invalid params: tools/call needs the tool's name", Value::Null)) };
            if !(params["arguments"].is_null() || params["arguments"].is_object()) {
                return Some(rpc_error(id, -32602, "Invalid params: arguments is a JSON object", Value::Null));
            }
            let called = operator.call(name, &params["arguments"]).await;
            if called.amiss == Some(Amiss::NoSuchTool) {
                return Some(rpc_error(id, -32602, &format!("Unknown tool: {}", short(name, 60)), Value::Null));
            }
            let mut content = vec![json!({"type": "text", "text": called.said.to_string()})];
            if let Some(png) = &called.picture {
                content.push(json!({"type": "image", "data": base64(png), "mimeType": "image/png"}));
            }
            // Arguments that do not fit are a tool's error, which a model can read and mend, not the protocol's.
            json!({"content": content, "isError": called.amiss.is_some()})
        }
        _ => return Some(rpc_error(id, -32601, "Method not found", Value::Null)),
    };
    if stateless {
        (result["resultType"], result["_meta"]) = (json!("complete"), json!({META_SERVER: server}));
    }
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

/// Serves MCP over a stream, one JSON message a line, until the client closes it. Tool calls are carried out one at
/// a time in the order they arrive, apart from the reading, so that a ping is answered while the arm is moving.
pub async fn serve<R: AsyncRead + Unpin, W: AsyncWrite + Unpin + Send + 'static>(operator: Operator, read: R, mut write: W) {
    let (say, mut said) = mpsc::unbounded_channel::<String>();
    let writer = tokio::spawn(async move {
        while let Some(line) = said.recv().await {
            if write.write_all(line.as_bytes()).await.is_err() || write.flush().await.is_err() {
                break;
            }
        }
    });
    let (queue, mut queued) = mpsc::unbounded_channel::<Value>();
    let worker = tokio::spawn({
        let (operator, say) = (operator.clone(), say.clone());
        async move {
            while let Some(message) = queued.recv().await {
                if let Some(answered) = answer(&operator, &message).await {
                    let _ = say.send(format!("{answered}\n"));
                }
            }
        }
    });
    let mut lines = BufReader::new(read).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            let _ = say.send(format!("{}\n", rpc_error(&Value::Null, -32700, "Parse error", Value::Null)));
            continue;
        };
        if message["method"] == "tools/call" {
            let _ = queue.send(message);
        } else if let Some(answered) = answer(&operator, &message).await {
            let _ = say.send(format!("{answered}\n"));
        }
    }
    drop((queue, say));
    let _ = worker.await;
    let _ = writer.await;
}

/// `factory mcp`: joins this process's standard input and output to an episode's socket, so that an MCP client
/// which starts its servers as commands can reach an environment that outlives it. It sends the token and then
/// carries bytes; it knows nothing of the episode and holds nothing of it.
pub async fn bridge(socket: &Path, token: &str) -> Result<()> {
    let stream = tokio::net::UnixStream::connect(socket).await.with_context(|| format!("connecting to {}", socket.display()))?;
    let (mut from, mut to) = stream.into_split();
    to.write_all(format!("{token}\n").as_bytes()).await?;
    let up = async {
        let (mut stdin, mut buf) = (tokio::io::stdin(), vec![0u8; 1 << 16]);
        while let Ok(n) = stdin.read(&mut buf).await {
            if n == 0 || to.write_all(&buf[..n]).await.is_err() {
                break;
            }
        }
        let _ = to.shutdown().await;
    };
    let down = async {
        let (mut stdout, mut buf) = (tokio::io::stdout(), vec![0u8; 1 << 16]);
        while let Ok(n) = from.read(&mut buf).await {
            if n == 0 || stdout.write_all(&buf[..n]).await.is_err() || stdout.flush().await.is_err() {
                break;
            }
        }
    };
    tokio::pin!(up, down);
    // The client closing its end is the signal to stop: what the environment still has to say is given five seconds.
    tokio::select! {
        _ = &mut down => {}
        _ = &mut up => { let _ = tokio::time::timeout(Duration::from_secs(5), &mut down).await; }
    }
    Ok(())
}

/// A model on a server that takes OpenAI's chat completions requests.
pub struct Api {
    /// The server's base address, without `/chat/completions`.
    pub url: String,
    pub model: String,
    pub key: String,
    /// The longest reply to ask for.
    pub max_tokens: u64,
}

impl Api {
    /// Found in the environment: ERRATA_MODEL_URL, ERRATA_MODEL_NAME unless the agent names the
    /// model, ERRATA_MODEL_KEY if the server wants one, ERRATA_MODEL_MAX_TOKENS (16000).
    pub fn from_env(model: &str) -> Result<Api> {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let url = var("ERRATA_MODEL_URL").context("an api: agent needs ERRATA_MODEL_URL, the base address of a server that takes OpenAI's chat completions requests")?;
        let model = if model.is_empty() { var("ERRATA_MODEL_NAME").context("name the model as api:NAME, or set ERRATA_MODEL_NAME")? } else { model.to_string() };
        let max_tokens = var("ERRATA_MODEL_MAX_TOKENS").map(|n| n.parse().context("ERRATA_MODEL_MAX_TOKENS must be a whole number")).transpose()?.unwrap_or(16000);
        Ok(Api { url: url.trim_end_matches('/').trim_end_matches("/chat/completions").to_string(), model, key: var("ERRATA_MODEL_KEY").unwrap_or_default(), max_tokens })
    }

    /// One completion. A server that is busy or failing (429, 5xx, or no answer) is asked again, four times in all.
    async fn complete(&self, http: &reqwest::Client, body: &Value) -> Result<Value> {
        let mut last = String::new();
        for attempt in 0..4u32 {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_secs(1 << attempt)).await;
            }
            let mut request = http.post(format!("{}/chat/completions", self.url)).timeout(Duration::from_secs(900)).header("content-type", "application/json").body(body.to_string());
            if !self.key.is_empty() {
                request = request.bearer_auth(&self.key);
            }
            let reply = match request.send().await {
                Ok(reply) => reply,
                Err(e) => {
                    last = format!("{e}");
                    continue;
                }
            };
            let (status, text) = (reply.status(), reply.text().await.unwrap_or_default());
            if status.is_success() {
                return serde_json::from_str(&text).context("the model's server did not answer in JSON");
            }
            last = format!("{status}: {}", short(&text, 600));
            if !(status.as_u16() == 429 || status.is_server_error()) {
                break;
            }
        }
        bail!("the model's server at {} answered {last}", self.url)
    }
}

/// Who operates the cell.
pub enum Agent {
    /// One of the simulator's own scripted operators: noop, random, reference and whatever else it has.
    Baseline(String),
    /// The `claude` CLI run headless against the MCP server, with the model named.
    Claude(String),
    /// The `codex` CLI run as an app server with the cell's tools as its client's, with the model named, or the
    /// first of the CLI's own list if none is.
    Codex(String),
    /// This program's own loop against a chat completions server.
    Api(Api),
}

impl Agent {
    pub fn parse(spec: &str) -> Result<Agent> {
        match spec.split_once(':') {
            // Which operators there are is the simulator's to say: one it does not have ends the episode on an error that names them.
            Some(("baseline", name)) if named(name) => Ok(Agent::Baseline(name.to_string())),
            Some(("claude", model)) if !model.is_empty() && model.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-[]".contains(&b)) => Ok(Agent::Claude(model.to_string())),
            Some(("codex", model)) if model.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)) => Ok(Agent::Codex(model.to_string())),
            Some(("api", model)) => Ok(Agent::Api(Api::from_env(model)?)),
            _ => bail!("-agent {spec:?} is not baseline:NAME (noop, random, reference), claude:MODEL, codex:[MODEL] or api:[MODEL]"),
        }
    }

    pub fn spec(&self) -> String {
        match self {
            Agent::Baseline(name) => format!("baseline:{name}"),
            Agent::Claude(model) => format!("claude:{model}"),
            Agent::Codex(model) => format!("codex:{model}"),
            Agent::Api(api) => format!("api:{}", api.model),
        }
    }

    /// The folder an agent's episodes are kept in: its spec in lower-case letters, digits and hyphens.
    pub fn folder(&self) -> String {
        let mut name = String::new();
        for c in self.spec().to_lowercase().chars() {
            if c.is_ascii_lowercase() || c.is_ascii_digit() {
                name.push(c);
            } else if !name.ends_with('-') {
                name.push('-');
            }
        }
        name.trim_matches('-').chars().take(64).collect()
    }
}

/// What every agent is held to, whatever it is: model turns and seconds on the wall for one episode. A turn is one
/// reply of the model, with however many tool calls it holds. The shift's own clock ends an episode in any case.
pub struct Budget {
    pub turns: u64,
    pub seconds: u64,
}

/// What an agent has used, kept where the runner can read it when the agent is cut off.
#[derive(Default)]
struct Tally {
    turns: u64,
    /// Input tokens of every kind, those of them read from a cache and written to one, and output tokens.
    tokens: Option<[u64; 4]>,
    usd: Option<f64>,
    /// The agent's program was stopped before it gave its count for the last stretch of the conversation.
    cut: bool,
    nudged: bool,
    /// What the agent's own program said of itself.
    about: Value,
}

impl Tally {
    fn spend(&mut self, input: u64, cached_read: u64, cached_write: u64, output: u64) {
        let t = self.tokens.get_or_insert([0; 4]);
        (t[0], t[1], t[2], t[3]) = (t[0] + input, t[1] + cached_read, t[2] + cached_write, t[3] + output);
    }
}

/// How an agent's part ended, short of an error.
enum Stop {
    /// The simulator said the shift was over.
    Over,
    /// The agent stopped calling tools, was nudged, and stopped again.
    Quiet,
    /// The agent used its turns.
    Turns,
    /// A scripted operator inside the simulator worked the shift.
    Scripted,
    /// No such operator there yet, and the one asked for does nothing: the runner ends the shift at once.
    Nothing,
}

/// This program's own loop for a model behind a chat completions server: the system prompt, the brief, and then
/// the model's tool calls answered one by one until the shift is over, the model has stopped twice, or its turns
/// are used. A tool message cannot carry a picture on every such server, so a picture is not put in one: the tool
/// message says "attached" and a user message with the picture follows the turn's tool messages.
async fn converse(api: &Api, env: &Environment, brief: &str, budget: &Budget, tally: &Lock<Tally>) -> Result<Stop> {
    let (http, operator) = (reqwest::Client::new(), env.operator());
    let tools: Vec<Value> = operator.tools().await.iter().map(|t| json!({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}})).collect();
    let mut messages = vec![json!({"role": "system", "content": SYSTEM}), json!({"role": "user", "content": brief})];
    loop {
        if tally.lock().unwrap().turns >= budget.turns {
            return Ok(Stop::Turns);
        }
        let reply = api.complete(&http, &json!({"model": api.model, "max_tokens": api.max_tokens, "messages": messages, "tools": tools})).await?;
        let message = &reply["choices"][0]["message"];
        if !message.is_object() {
            bail!("the model's server answered without a message: {}", short(&reply.to_string(), 300));
        }
        {
            let (mut tally, usage) = (tally.lock().unwrap(), &reply["usage"]);
            tally.turns += 1;
            if usage.is_object() {
                tally.spend(usage["prompt_tokens"].as_u64().unwrap_or(0), usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0), 0, usage["completion_tokens"].as_u64().unwrap_or(0));
            }
            // Some servers (OpenRouter) say what a completion cost.
            if let Some(cost) = usage["cost"].as_f64() {
                tally.usd = Some(tally.usd.unwrap_or(0.0) + cost);
            }
        }
        // The reply's text, whether it came as one string or in parts.
        let text: String = message["content"].as_str().map(str::to_string).unwrap_or_else(|| message["content"].as_array().into_iter().flatten().filter_map(|part| part["text"].as_str()).collect());
        if !text.trim().is_empty() {
            env.note("model", text.trim()).await;
        }
        let calls = message["tool_calls"].as_array().cloned().unwrap_or_default();
        let mut kept = json!({"role": "assistant", "content": message["content"]});
        if !calls.is_empty() {
            kept["tool_calls"] = json!(calls);
        }
        // How a server that shows a model's reasoning has it carried from one turn to the next.
        if !message["reasoning_details"].is_null() {
            kept["reasoning_details"] = message["reasoning_details"].clone();
        }
        messages.push(kept);
        if calls.is_empty() {
            if std::mem::replace(&mut tally.lock().unwrap().nudged, true) {
                return Ok(Stop::Quiet);
            }
            env.note("runner", NUDGE).await;
            messages.push(json!({"role": "user", "content": NUDGE}));
            continue;
        }
        let mut pictures = Vec::new();
        for call in &calls {
            // The arguments come as JSON in a string; a string that is not JSON is passed on as it is and refused as arguments that do not fit.
            let args = match &call["function"]["arguments"] {
                Value::String(text) if text.trim().is_empty() => json!({}),
                Value::String(text) => serde_json::from_str(text).unwrap_or_else(|_| json!(text)),
                other => other.clone(),
            };
            let called = operator.call(call["function"]["name"].as_str().unwrap_or_default(), &args).await;
            messages.push(json!({"role": "tool", "tool_call_id": call["id"], "content": called.said.to_string()}));
            pictures.extend(called.picture);
            if called.over {
                return Ok(Stop::Over);
            }
        }
        if !pictures.is_empty() {
            let mut content = vec![json!({"type": "text", "text": "The pictures your calls returned, in the order of the calls. They are given here because a tool's result cannot carry a picture."})];
            content.extend(pictures.iter().map(|png| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64(png))}})));
            messages.push(json!({"role": "user", "content": content}));
        }
    }
}

/// Runs the `claude` CLI headless as the operator. It is given this program's system prompt in place of its own,
/// none of its own tools, no MCP server but the cell's, whose tools are allowed beforehand so that nothing waits on a
/// question, and none of the user's settings, hooks, memory or connectors; it starts in an empty folder. The brief
/// goes in on standard input as the first message, and the nudge as a second if it comes to that, so that the one
/// process and its one connection to the cell last the episode. Its turns, tokens and cost are read from what it
/// prints. If it reports any tool that is not the cell's the episode is abandoned.
async fn claude(shop: &Shop, model: &str, env: &Environment, brief: &str, budget: &Budget, tally: &Lock<Tally>, out: &Path) -> Result<Stop> {
    let (door, hold) = env.open_held()?;
    let config = env.beside("mcp.json");
    std::fs::write(&config, json!({"mcpServers": {"cell": {"type": "stdio", "command": shop.bridge, "args": ["mcp", "-socket", door.socket], "env": {"ERRATA_FACTORY_TOKEN": door.token}}}}).to_string())?;
    let cli = shop.claude.display();
    let mut cmd = tokio::process::Command::new(&shop.claude);
    cmd.args(["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--model", model, "--system-prompt", SYSTEM, "--tools", "", "--strict-mcp-config", "--mcp-config"]).arg(&config);
    cmd.args(["--setting-sources", "", "--settings", r#"{"disableAllHooks":true}"#, "--allowedTools", "mcp__cell", "--no-session-persistence", "--disable-slash-commands"]);
    cmd.envs([("ENABLE_CLAUDEAI_MCP_SERVERS", "false"), ("CLAUDE_CODE_DISABLE_CLAUDE_MDS", "1"), ("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "1"), ("CLAUDE_CODE_DISABLE_ADVISOR_TOOL", "1")]);
    cmd.current_dir(env.desk()?).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(std::fs::File::create(out.join("agent.log"))?).kill_on_drop(true);
    let mut child = cmd.spawn().with_context(|| format!("starting {cli}"))?;
    let mut stdin = child.stdin.take().context("the claude CLI has no standard input")?;
    let mut lines = BufReader::new(child.stdout.take().context("the claude CLI has no standard output")?).lines();
    // Everything the CLI prints, kept if asked for: it holds every picture again, so it is large.
    let mut stream = match std::env::var("ERRATA_FACTORY_KEEP_STREAM") {
        Ok(keep) if !keep.is_empty() => Some(std::fs::File::create(out.join("agent-stream.jsonl"))?),
        _ => None,
    };
    let said = |text: &str| format!("{}\n", json!({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}));
    stdin.write_all(said(brief).as_bytes()).await?;
    let cells: BTreeSet<String> = env.tool_names().await.into_iter().map(|name| format!("mcp__cell__{name}")).collect();
    let (mut turns, mut asked) = (BTreeSet::new(), BTreeSet::new());
    // The CLI counts tokens for each stretch of the conversation when the stretch ends. Until then what it has told
    // of each reply stands in, so that an agent stopped in the middle of a stretch is not recorded as having used
    // nothing: those figures have the input right and the output short, being told as the reply begins.
    let (mut settled, mut open) = ([0u64; 4], BTreeMap::<String, [u64; 4]>::new());
    let counts = |usage: &Value| {
        let count = |k: &str| usage[k].as_u64().unwrap_or(0);
        [count("input_tokens") + count("cache_read_input_tokens") + count("cache_creation_input_tokens"), count("cache_read_input_tokens"), count("cache_creation_input_tokens"), count("output_tokens")]
    };
    let stop = loop {
        let Some(line) = lines.next_line().await? else {
            let log = std::fs::read_to_string(out.join("agent.log")).unwrap_or_default();
            bail!("the claude CLI ended without a result: {}", log.trim().lines().last().unwrap_or("it did not say why"));
        };
        if let Some(stream) = &mut stream {
            let _ = writeln!(stream, "{line}");
        }
        let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
        match (event["type"].as_str().unwrap_or_default(), event["subtype"].as_str().unwrap_or_default()) {
            ("system", "init") => {
                let given: BTreeSet<String> = event["tools"].as_array().into_iter().flatten().filter_map(|t| t.as_str().map(str::to_string)).collect();
                tally.lock().unwrap().about = json!({"cli": "claude", "version": event["claude_code_version"], "model": event["model"], "tools": given, "mcp_servers": event["mcp_servers"], "permission_mode": event["permissionMode"]});
                if given != cells {
                    bail!("the claude CLI offered the model tools that are not exactly the cell's: {}", given.symmetric_difference(&cells).cloned().collect::<Vec<_>>().join(", "));
                }
            }
            ("assistant", _) => {
                // One reply of the model comes as several events, one for each part of it, under one id.
                if let Some(id) = event["message"]["id"].as_str().filter(|_| event["message"]["usage"].is_object()) {
                    open.insert(id.to_string(), counts(&event["message"]["usage"]));
                    let mut tally = tally.lock().unwrap();
                    (tally.tokens, tally.cut) = (Some(std::array::from_fn(|i| settled[i] + open.values().map(|reply| reply[i]).sum::<u64>())), true);
                }
                if let Some(id) = event["message"]["id"].as_str().filter(|id| !turns.contains(*id)) {
                    // A reply past the limit is not counted, and none of its calls is let through.
                    hold.clear();
                    if turns.len() as u64 >= budget.turns {
                        env.shut();
                        break Stop::Turns;
                    }
                    turns.insert(id.to_string());
                    tally.lock().unwrap().turns = turns.len() as u64;
                }
                for part in event["message"]["content"].as_array().into_iter().flatten() {
                    if let Some(text) = part["text"].as_str().filter(|t| part["type"] == "text" && !t.trim().is_empty()) {
                        env.note("model", text.trim()).await;
                    }
                    // A call the model asks for is let through once, however often the CLI tells of it.
                    if part["type"] == "tool_use" && part["id"].as_str().is_some_and(|id| asked.insert(id.to_string())) {
                        hold.admit();
                    }
                }
            }
            ("result", how) => {
                {
                    // The tokens are those since the last result; the dollars are a running total.
                    let (mut tally, stretch) = (tally.lock().unwrap(), counts(&event["usage"]));
                    settled = std::array::from_fn(|i| settled[i] + stretch[i]);
                    open.clear();
                    (tally.tokens, tally.cut) = (Some(settled), false);
                    if let Some(cost) = event["total_cost_usd"].as_f64() {
                        tally.usd = Some(cost);
                    }
                }
                if env.over().await.is_some() {
                    break Stop::Over;
                }
                if event["is_error"] == true {
                    bail!("the claude CLI ended on an error ({how}): {}", short(event["result"].as_str().unwrap_or_default(), 300));
                }
                if turns.len() as u64 >= budget.turns {
                    break Stop::Turns;
                }
                if std::mem::replace(&mut tally.lock().unwrap().nudged, true) {
                    break Stop::Quiet;
                }
                env.note("runner", NUDGE).await;
                stdin.write_all(said(NUDGE).as_bytes()).await?;
            }
            _ => {}
        }
    };
    // Closing its input is how the CLI is told to end once it has nothing in hand; it is given a few seconds before
    // it is stopped. Past the turn limit it is in the middle of a reply, and is stopped at once.
    drop(stdin);
    if matches!(stop, Stop::Turns) || tokio::time::timeout(Duration::from_secs(5), child.wait()).await.is_err() {
        let _ = child.kill().await;
    }
    Ok(stop)
}

/// What of the `codex` CLI is switched off by name for an episode: its shell (two of them), its agents, its timer,
/// the account's connectors and plugins and the tools they suggest, its skills' search, its making and reading of
/// pictures on its own, its goals, hooks, memories, and its use of a browser and of the screen.
pub const CODEX_OFF: [&str; 16] = ["shell_tool", "unified_exec", "multi_agent", "multi_agent_v2", "sleep_tool", "apps", "plugins", "tool_suggest", "skill_search", "image_generation", "view_image", "goals", "hooks", "memories", "browser_use", "computer_use"];

/// And what is set: no web search, none of the skills that come with it, none of the messages it adds of its own
/// (permissions, the folder and date, connectors), nothing read from an AGENTS.md, no tool for asking the user and
/// none for a plan, and no history kept of what it was told.
pub const CODEX_SET: [&str; 9] = [r#"web_search="disabled""#, "skills.bundled.enabled=false", "include_permissions_instructions=false", "include_environment_context=false", "include_apps_instructions=false", "project_doc_max_bytes=0", "tools.experimental_request_user_input.enabled=false", "tools.update_plan.enabled=false", r#"history.persistence="none""#];

/// The CLI's list of models, as `codex debug models` gave it, for each CLI asked: asked for once in a round.
static CATALOGUES: Mutex<BTreeMap<PathBuf, Value>> = Mutex::const_new(BTreeMap::new());

/// The folder the `codex` CLI is given as its home, made if it is not there: one only this user can enter, with a
/// link to the login the user's own home has and nothing else of the user's. The CLI keeps its own state in it. The
/// login is linked and not copied because the CLI renews it from time to time, and a copy renewed here would leave
/// the user's own stale. A home with configuration in it is refused.
pub fn codex_home(shop: &Shop) -> Result<PathBuf> {
    use std::os::unix::fs::DirBuilderExt;
    let home = &shop.codex_home;
    if !home.is_dir() {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(home).with_context(|| format!("making {}", home.display()))?;
    }
    if let Some(theirs) = ["config.toml", "AGENTS.md", "AGENTS.override.md", "hooks.json"].iter().find(|name| home.join(name).exists()) {
        bail!("{} has a {theirs} in it: the codex CLI's home for episodes holds a login and no configuration", home.display());
    }
    let auth = home.join("auth.json");
    if auth.symlink_metadata().is_err() {
        let theirs = std::env::var_os("CODEX_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".codex"))).context("neither CODEX_HOME nor HOME says where the codex CLI's login is")?.join("auth.json");
        if !theirs.is_file() {
            bail!("{} is not there: log in with `codex login` first", theirs.display());
        }
        // Two episodes may come here at once; the second finds the link made.
        if let Err(e) = std::os::unix::fs::symlink(&theirs, &auth) && e.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(e).with_context(|| format!("linking {}", auth.display()));
        }
    }
    home.canonicalize().with_context(|| format!("finding {}", home.display()))
}

/// The CLI's own entry for a model, changed so that the model is given tools one by one and none of the CLI's. The
/// CLI's list says, for each model, that every tool is to be reached through a JavaScript interpreter of the CLI's
/// (`tool_mode`), that the model may start agents, edit files and search the web, and what it is told before
/// anything else; no setting overrides the list, so the CLI is given this list of one in its place.
fn codex_entry(mut entry: Value) -> Value {
    if let Some(e) = entry.as_object_mut() {
        for gone in ["tool_mode", "multi_agent_version", "multi_agent_reasoning_effort", "multi_agent_tools_in_code_mode", "apply_patch_tool_type", "web_search_tool_type"] {
            e.remove(gone);
        }
        e.insert("model_messages".into(), Value::Null);
        e.insert("experimental_supported_tools".into(), json!([]));
        e.insert("supports_search_tool".into(), json!(false));
        e.insert("shell_type".into(), json!("disabled"));
        e.insert("base_instructions".into(), json!(SYSTEM));
    }
    entry
}

/// The entry of the CLI's list for the model named, or for the first of the models the list shows if none is named.
async fn codex_model(shop: &Shop, home: &Path, desk: &Path, model: &str) -> Result<Value> {
    let mut catalogues = CATALOGUES.lock().await;
    if !catalogues.contains_key(&shop.codex) {
        let said = tokio::process::Command::new(&shop.codex).args(["debug", "models"]).env("CODEX_HOME", home).current_dir(desk).stdin(Stdio::null()).output().await.with_context(|| format!("starting {}", shop.codex.display()))?;
        let list = serde_json::from_slice::<Value>(&said.stdout).ok().filter(|list| list["models"].as_array().is_some_and(|models| !models.is_empty()));
        let list = list.with_context(|| format!("`codex debug models` gave no list of models: {}", short(String::from_utf8_lossy(&said.stderr).trim().lines().last().unwrap_or("it did not say why"), 300)))?;
        catalogues.insert(shop.codex.clone(), list);
    }
    let models = catalogues[&shop.codex]["models"].as_array().cloned().unwrap_or_default();
    let found = match model {
        "" => models.iter().filter(|m| m["visibility"] == "list").min_by_key(|m| m["priority"].as_i64().unwrap_or(i64::MAX)),
        named => models.iter().find(|m| m["slug"] == named),
    };
    found.cloned().with_context(|| format!("the codex CLI has no model {model:?}; it has {}", models.iter().filter_map(|m| m["slug"].as_str()).collect::<Vec<_>>().join(", ")))
}

async fn tell(stdin: &mut tokio::process::ChildStdin, message: Value) -> Result<()> {
    stdin.write_all(format!("{message}\n").as_bytes()).await.context("the codex CLI has stopped reading")
}

/// Runs the `codex` CLI as the operator. It is started as `codex app-server`, which speaks JSON-RPC, a message a
/// line, on its standard input and output, and this is its client. The conversation is begun with this program's
/// system prompt as the model's base instructions and the cell's tools as the client's own ("dynamic") tools, in an
/// empty folder, kept nowhere; the brief is the first turn, and the nudge a second if it comes to that. A call of a
/// tool comes back as a request, is answered from `Operator`, and a picture goes with the answer as a picture. The
/// CLI's own tools are all switched off (`CODEX_OFF`, `CODEX_SET`, `codex_entry`) and its home is `codex_home`.
///
/// The CLI is asked to tell every item that passes between it and the model. The first is the list of tools the
/// model is given, and the episode is abandoned unless that list is exactly the cell's; it is abandoned too if the
/// CLI has an MCP server or a hook, begins any piece of work that is not a message or a call of the cell's, or asks
/// its client for anything but such a call. A reply of the model is a turn: it begins with the first item the model
/// sends and ends when the CLI tells of the reply's tokens. The CLI says nothing of dollars.
async fn codex(shop: &Shop, model: &str, env: &Environment, brief: &str, budget: &Budget, tally: &Lock<Tally>, out: &Path) -> Result<Stop> {
    let (operator, desk, home) = (env.operator(), env.desk()?, codex_home(shop)?);
    let offered = operator.tools().await;
    let cells: BTreeSet<String> = offered.iter().filter_map(|t| t["name"].as_str().map(str::to_string)).collect();
    let entry = codex_model(shop, &home, &desk, model).await?;
    let slug = entry["slug"].as_str().context("the codex CLI's list has a model with no name")?.to_string();
    let catalogue = env.beside("models.json");
    std::fs::write(&catalogue, json!({"models": [codex_entry(entry.clone())]}).to_string())?;
    let mut args = vec!["app-server".to_string(), "-c".into(), format!("model_catalog_json={}", json!(catalogue))];
    args.extend(CODEX_SET.iter().flat_map(|set| ["-c".to_string(), set.to_string()]));
    args.extend(CODEX_OFF.iter().flat_map(|off| ["--disable".to_string(), off.to_string()]));
    let mut cmd = tokio::process::Command::new(&shop.codex);
    cmd.args(&args).env("CODEX_HOME", &home);
    cmd.current_dir(&desk).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(std::fs::File::create(out.join("agent.log"))?).kill_on_drop(true);
    let mut child = cmd.spawn().with_context(|| format!("starting {}", shop.codex.display()))?;
    let mut stdin = child.stdin.take().context("the codex CLI has no standard input")?;
    let mut lines = BufReader::new(child.stdout.take().context("the codex CLI has no standard output")?).lines();
    let mut stream = match std::env::var("ERRATA_FACTORY_KEEP_STREAM") {
        Ok(keep) if !keep.is_empty() => Some(std::fs::File::create(out.join("agent-stream.jsonl"))?),
        _ => None,
    };
    // The requests this makes, by the id each is sent under, in the order they are made: each waits for the last.
    const ASKED: [&str; 5] = ["", "initialize", "mcpServerStatus/list", "hooks/list", "thread/start"];
    tell(&mut stdin, json!({"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "errata-factory", "title": "factoryfactory", "version": env!("CARGO_PKG_VERSION")}, "capabilities": {"experimentalApi": true, "optOutNotificationMethods": ["item/agentMessage/delta"]}}})).await?;
    let (mut thread, mut sent) = (String::new(), 4u64);
    // Whether the list of tools has been told, whether a reply of the model is under way, how many there have been,
    // what the model was sent that is not the brief or the nudge, and when the shift was found to be over.
    let (mut shown, mut open, mut turns, mut framing, mut over) = (false, false, 0u64, Vec::<Value>::new(), None::<Instant>);
    let stop = loop {
        // Once the shift is over the CLI is given five seconds to tell of the last reply's tokens.
        let line = match over {
            Some(at) => match tokio::time::timeout(Duration::from_secs(5).saturating_sub(at.elapsed()), lines.next_line()).await {
                Ok(line) => line?,
                Err(_) => break Stop::Over,
            },
            None => lines.next_line().await?,
        };
        let Some(line) = line else {
            if over.is_some() {
                break Stop::Over;
            }
            let log = std::fs::read_to_string(out.join("agent.log")).unwrap_or_default();
            bail!("the codex CLI ended before the shift did: {}", log.trim().lines().last().unwrap_or("it did not say why"));
        };
        if let Some(stream) = &mut stream {
            let _ = writeln!(stream, "{line}");
        }
        let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
        let (method, params, item) = (event["method"].as_str().unwrap_or_default(), &event["params"], &event["params"]["item"]);
        let kind = item["type"].as_str().unwrap_or_default();
        // An answer to one of this program's requests.
        if method.is_empty() {
            let id = event["id"].as_u64().unwrap_or(0);
            let asked = ASKED.get(id as usize).copied().unwrap_or("turn/start");
            if !event["error"].is_null() {
                bail!("the codex CLI refused {asked}: {}", short(event["error"]["message"].as_str().unwrap_or_default(), 600));
            }
            let result = &event["result"];
            match id {
                1 => {
                    tally.lock().unwrap().about = json!({"cli": "codex", "user_agent": result["userAgent"], "home": home, "command": args, "system_prompt_given_as": "the model's base instructions, in place of the CLI's own: in the entry of the CLI's list of models that it is started with and again when the conversation is begun. The CLI sends them to the model as the first message, from the developer", "model_entry": {"taken_from": "codex debug models", "removed": ["tool_mode", "multi_agent_version", "multi_agent_reasoning_effort", "multi_agent_tools_in_code_mode", "apply_patch_tool_type", "web_search_tool_type", "model_messages"], "set": {"experimental_supported_tools": [], "supports_search_tool": false, "shell_type": "disabled", "base_instructions": "the system prompt"}, "tool_mode_was": entry["tool_mode"], "reasoning_effort": entry["default_reasoning_level"], "verbosity": entry["default_verbosity"], "context_window": entry["context_window"]}});
                    tell(&mut stdin, json!({"method": "initialized"})).await?;
                    tell(&mut stdin, json!({"id": 2, "method": "mcpServerStatus/list", "params": {}})).await?;
                }
                2 => {
                    if result["data"].as_array().is_none_or(|servers| !servers.is_empty()) {
                        bail!("the codex CLI has MCP servers, and is to have none: {}", short(&result.to_string(), 300));
                    }
                    tell(&mut stdin, json!({"id": 3, "method": "hooks/list", "params": {"cwds": [desk]}})).await?;
                }
                3 => {
                    if result["data"].as_array().is_none_or(|folders| folders.iter().any(|f| f["hooks"].as_array().is_none_or(|hooks| !hooks.is_empty()))) {
                        bail!("the codex CLI has hooks, and is to have none: {}", short(&result.to_string(), 300));
                    }
                    let tools: Vec<Value> = offered.iter().map(|t| json!({"type": "function", "name": t["name"], "description": t["description"], "inputSchema": t["inputSchema"]})).collect();
                    tell(&mut stdin, json!({"id": 4, "method": "thread/start", "params": {"model": slug, "cwd": desk, "approvalPolicy": "never", "sandbox": "read-only", "baseInstructions": SYSTEM, "dynamicTools": tools, "ephemeral": true, "experimentalRawEvents": true}})).await?;
                }
                4 => {
                    thread = result["thread"]["id"].as_str().context("the codex CLI began no conversation")?.to_string();
                    {
                        let mut tally = tally.lock().unwrap();
                        for (key, said) in [("model", "model"), ("model_provider", "modelProvider"), ("instruction_sources", "instructionSources"), ("approval_policy", "approvalPolicy"), ("sandbox", "sandbox"), ("reasoning_effort_asked_for", "reasoningEffort")] {
                            tally.about[key] = result[said].clone();
                        }
                    }
                    if result["model"] != slug.as_str() || result["instructionSources"].as_array().is_none_or(|sources| !sources.is_empty()) {
                        bail!("the codex CLI began with the model {} and instructions from {}, not with {slug} and none", result["model"], result["instructionSources"]);
                    }
                    sent += 1;
                    tell(&mut stdin, json!({"id": sent, "method": "turn/start", "params": {"threadId": thread, "input": [{"type": "text", "text": brief}]}})).await?;
                }
                _ => {}
            }
            continue;
        }
        // The model's part of the conversation: what it sends, a call that comes of it, and the count that closes a reply.
        let models = match method {
            "item/tool/call" | "rawResponse/completed" => true,
            "rawResponseItem/completed" => kind == "reasoning" || kind.ends_with("_call") || (kind == "message" && item["role"] == "assistant"),
            _ => false,
        };
        if models && !open {
            if over.is_some() {
                break Stop::Over;
            }
            if !shown {
                bail!("the codex CLI did not tell what tools it gave the model before the model replied");
            }
            // A reply past the limit is not counted, and its calls are not answered.
            if turns >= budget.turns {
                env.shut();
                break Stop::Turns;
            }
            (turns, open) = (turns + 1, true);
            let mut tally = tally.lock().unwrap();
            (tally.turns, tally.cut) = (turns, true);
        }
        match method {
            "rawResponseItem/completed" if kind == "additional_tools" => {
                // A tool in the plain namespace goes by its name, and one in another by both.
                let mut given = BTreeSet::new();
                for tool in item["tools"].as_array().into_iter().flatten() {
                    match tool["tools"].as_array() {
                        Some(inside) => given.extend(inside.iter().map(|t| match (tool["name"].as_str().unwrap_or_default(), t["name"].as_str().unwrap_or("a tool with no name")) {
                            ("functions", name) => name.to_string(),
                            (space, name) => format!("{space}.{name}"),
                        })),
                        None => drop(given.insert(tool["name"].as_str().unwrap_or(tool["type"].as_str().unwrap_or("a tool with no name")).to_string())),
                    }
                }
                tally.lock().unwrap().about["tools"] = json!(given);
                if given != cells {
                    bail!("the codex CLI offered the model tools that are not exactly the cell's: {}", given.symmetric_difference(&cells).cloned().collect::<Vec<_>>().join(", "));
                }
                shown = true;
            }
            "rawResponseItem/completed" if kind == "message" && item["role"] != "assistant" => {
                // Everything the model is sent besides the brief and the nudge is kept, to be read in agent.json.
                let text: String = item["content"].as_array().into_iter().flatten().map(|part| part["text"].as_str().unwrap_or("(a part that is not text)")).collect::<Vec<_>>().join("\n");
                let told = json!({"role": item["role"], "text": text});
                if text != brief && text != NUDGE && !framing.contains(&told) {
                    framing.push(told);
                    tally.lock().unwrap().about["messages_besides_the_brief"] = json!(framing);
                }
            }
            "rawResponseItem/completed" if kind.ends_with("_call") && kind != "function_call" => bail!("the codex CLI let the model use a tool of the CLI's own: {}", short(&item.to_string(), 300)),
            "rawResponse/completed" => {
                let count = |k: &str| params["usage"][k].as_u64().unwrap_or(0);
                let mut tally = tally.lock().unwrap();
                tally.spend(count("inputTokens"), count("cachedInputTokens"), count("cacheWriteInputTokens"), count("outputTokens"));
                (tally.cut, open) = (false, false);
                if over.is_some() {
                    break Stop::Over;
                }
            }
            "item/started" if !["userMessage", "agentMessage", "reasoning", "dynamicToolCall", "contextCompaction"].contains(&kind) => bail!("the codex CLI began work that is not a message or a call of the cell's: {}", short(&item.to_string(), 300)),
            "item/completed" if kind == "agentMessage" => {
                if let Some(text) = item["text"].as_str().filter(|t| !t.trim().is_empty()) {
                    env.note("model", text.trim()).await;
                }
            }
            "item/tool/call" => {
                let called = operator.call(params["tool"].as_str().unwrap_or_default(), &params["arguments"]).await;
                let mut content = vec![json!({"type": "inputText", "text": called.said.to_string()})];
                if let Some(png) = &called.picture {
                    content.push(json!({"type": "inputImage", "imageUrl": format!("data:image/png;base64,{}", base64(png))}));
                }
                tell(&mut stdin, json!({"id": event["id"], "result": {"contentItems": content, "success": called.amiss.is_none()}})).await?;
                if called.over && over.is_none() {
                    over = Some(Instant::now());
                }
            }
            "account/rateLimits/updated" => tally.lock().unwrap().about["rate_limits"] = json!({"plan": params["rateLimits"]["planType"], "primary": params["rateLimits"]["primary"], "secondary": params["rateLimits"]["secondary"], "reached": params["rateLimits"]["rateLimitReachedType"]}),
            "turn/completed" => {
                if env.over().await.is_some() {
                    break Stop::Over;
                }
                let (status, error) = (params["turn"]["status"].as_str().unwrap_or_default(), &params["turn"]["error"]);
                if status != "completed" {
                    bail!("the codex CLI's turn ended as {status} ({}): {}", error["codexErrorInfo"], short(error["message"].as_str().unwrap_or("it did not say why"), 1000));
                }
                if turns >= budget.turns {
                    break Stop::Turns;
                }
                if std::mem::replace(&mut tally.lock().unwrap().nudged, true) {
                    break Stop::Quiet;
                }
                env.note("runner", NUDGE).await;
                sent += 1;
                tell(&mut stdin, json!({"id": sent, "method": "turn/start", "params": {"threadId": thread, "input": [{"type": "text", "text": NUDGE}]}})).await?;
            }
            // Anything else the CLI asks of its client is a question for a person, or leave to do what no agent here may.
            asks if !event["id"].is_null() => bail!("the codex CLI asked its client for {asks}, which is not a call of the cell's"),
            _ => {}
        }
    };
    // Closing its input ends the CLI; it is given a few seconds, and past the turn limit, where it is in the middle of a reply, none.
    drop(stdin);
    if matches!(stop, Stop::Turns) || tokio::time::timeout(Duration::from_secs(5), child.wait()).await.is_err() {
        let _ = child.kill().await;
    }
    Ok(stop)
}

/// Written beside it and moved into place, so that a reader or a kill never finds half of it.
fn keep(file: &Path, what: &Value) -> Result<()> {
    let part = file.with_extension("json.part");
    std::fs::write(&part, serde_json::to_vec_pretty(what)?).and_then(|()| std::fs::rename(&part, file)).with_context(|| format!("writing {}", file.display()))
}

/// Runs one episode and keeps it in the job's folder: `transcript.jsonl` and `pictures/` as it goes, then
/// `score.json` (the simulator's account, asked for once the agent is gone) and `agent.json` (who the agent was,
/// what it was held to, what it used, how the episode ended, and the hashes of the task's file and the simulator's
/// scripts it ran on). Gives what it wrote as `agent.json`. An episode
/// that goes wrong is not an error of this function: it is an episode that ended on an error, and says so.
pub async fn episode(shop: &Shop, agent: &Agent, job: &Job<'_>, budget: &Budget) -> Value {
    let (began, started) = (Instant::now(), now());
    // What an earlier run of this episode left is not mixed with this one.
    for old in ["score.json", "agent.json", "transcript.jsonl", "simulator.log", "agent.log", "agent-stream.jsonl", "pictures"] {
        let old = job.out.join(old);
        let _ = if old.is_dir() { std::fs::remove_dir_all(&old) } else { std::fs::remove_file(&old) };
    }
    let tally = Lock::new(Tally::default());
    let (mut how, mut runner_ended, mut calls, mut task) = ("error", false, 0, Value::Null);
    let mut why: String;
    match Environment::start(shop, job).await {
        Err(e) => why = format!("{e:#}"),
        Ok(env) => {
            let play = async {
                let brief = env.brief().await?;
                if !matches!(agent, Agent::Baseline(_)) {
                    env.told(&brief).await;
                }
                match agent {
                    Agent::Baseline(name) if env.baseline(name).await? => Ok(Stop::Scripted),
                    Agent::Baseline(name) if name == "noop" => Ok(Stop::Nothing),
                    Agent::Baseline(name) => bail!("this simulator has no baseline instruction, so there is no {name} operator to run"),
                    Agent::Claude(model) => claude(shop, model, &env, &brief, budget, &tally, job.out).await,
                    Agent::Codex(model) => codex(shop, model, &env, &brief, budget, &tally, job.out).await,
                    Agent::Api(api) => converse(api, &env, &brief, budget, &tally).await,
                }
            };
            let stop = tokio::time::timeout(Duration::from_secs(budget.seconds), play).await;
            // The agent's process is gone by here, stopped if it had to be, and now its way in is shut as well.
            env.shut();
            let (over, broken) = (env.over().await, env.broken().await);
            (how, why) = match (&stop, &over, &broken) {
                (_, _, Some(broken)) => ("error", broken.clone()),
                (_, Some((tool, _, said)), _) => (if tool == "end_shift" { "end_shift" } else { "clock" }, format!("{tool} answered that the shift was {said}")),
                (Ok(Err(e)), ..) => ("error", format!("{e:#}")),
                (Err(_), ..) => ("time_limit", format!("the agent was given {} s and the shift was not over", budget.seconds)),
                (Ok(Ok(Stop::Turns)), ..) => ("turn_limit", format!("the agent was given {} turns and the shift was not over", budget.turns)),
                (Ok(Ok(Stop::Quiet)), ..) => ("stopped", "the agent stopped calling tools, was nudged once, and stopped again".to_string()),
                (Ok(Ok(Stop::Scripted)), ..) => ("baseline", "the simulator's own scripted operator worked the shift".to_string()),
                (Ok(Ok(Stop::Nothing)), ..) => ("baseline", "this simulator has no baseline instruction; an operator that does nothing is the runner ending the shift at once".to_string()),
                (Ok(Ok(Stop::Over)), ..) => ("error", "the agent's loop took the shift to be over and the simulator had not said so".to_string()),
            };
            // A shift the agent left open is ended, so that the account is always that of a finished shift.
            if over.is_none() && broken.is_none() && !matches!(stop, Ok(Ok(Stop::Scripted))) {
                env.end_shift().await;
                runner_ended = true;
            }
            calls = env.calls().await;
            match env.score().await {
                Ok(score) => {
                    task = score["task"].clone();
                    if let Err(e) = keep(&job.out.join("score.json"), &score) {
                        (how, why) = ("error", format!("{e:#}"));
                    }
                }
                Err(e) if how != "error" => (how, why) = ("error", format!("the simulator gave no account: {e:#}")),
                Err(_) => {}
            }
        }
    }
    let tally = tally.into_inner().unwrap();
    let (kind, model) = match agent {
        Agent::Baseline(_) => ("baseline", Value::Null),
        Agent::Claude(model) => ("claude", json!(model)),
        // With no model named, the one the CLI's list put first, as the CLI said it when the conversation began.
        Agent::Codex(model) if model.is_empty() => ("codex", tally.about["model"].clone()),
        Agent::Codex(model) => ("codex", json!(model)),
        Agent::Api(api) => ("api", json!(api.model)),
    };
    let record = json!({
        "agent": agent.spec(), "kind": kind, "model": model, "harness": HARNESS, "task": task, "seed": job.seed,
        // Enough to tell two salts apart, and not the salt.
        "salt_sha256": salted(job.salt),
        "ran_on": ran_on(job.task, &Scripts::own()),
        "budget": {"turns": budget.turns, "seconds": budget.seconds, "nudges": 1},
        "started": started, "wall_seconds": (began.elapsed().as_secs_f64() * 10.0).round() / 10.0, "turns": tally.turns, "tool_calls": calls,
        "tokens": tally.tokens.map(|t| json!({"input": t[0], "input_read_from_cache": t[1], "input_written_to_cache": t[2], "output": t[3]})),
        "tokens_from": match (agent, tally.tokens, tally.cut) {
            (_, None, _) => Value::Null,
            (Agent::Claude(_), _, false) => json!("the claude CLI's count for each stretch of the conversation"),
            (Agent::Claude(_), _, true) => json!("the claude CLI's count for each stretch of the conversation that it finished; for the one it was stopped in, what it told of each reply, where the output is short of what was written"),
            (Agent::Codex(_), _, false) => json!("the codex CLI's count for each reply of the model"),
            (Agent::Codex(_), _, true) => json!("the codex CLI's count for each reply of the model that it finished: the one it was stopped in is not in it"),
            _ => json!("the server's count for each completion"),
        },
        "usd": tally.usd, "usd_from": match (agent, tally.usd, tally.cut) {
            (_, None, _) => Value::Null,
            (Agent::Claude(_), _, false) => json!("the claude CLI's own figure, at list prices"),
            (Agent::Claude(_), _, true) => json!("the claude CLI's own figure, at list prices, as of the last stretch of the conversation it finished: the one it was stopped in is not in it"),
            _ => json!("the server's own figure for each completion"),
        },
        "ended": {"how": how, "why": why, "nudged": tally.nudged, "runner_ended_shift": runner_ended},
        "system_prompt": if kind == "baseline" { Value::Null } else { json!(SYSTEM) }, "nudge": if kind == "baseline" { Value::Null } else { json!(NUDGE) },
        "client": tally.about,
    });
    if let Err(e) = std::fs::create_dir_all(job.out).map_err(anyhow::Error::from).and_then(|()| keep(&job.out.join("agent.json"), &record)) {
        eprintln!("factory: {e:#}");
    }
    record
}

/// "0-4", "3" or "0,2,5-7": the seeds they name, each once, in order.
pub fn seeds(given: &str) -> Result<Vec<u64>> {
    let mut all = BTreeSet::new();
    for part in given.split(',') {
        let whole = |s: &str| s.trim().parse::<u64>().map_err(|_| anyhow!("-seeds {given:?} is not like 0-4 or 0,2,5"));
        match part.split_once('-') {
            Some((from, to)) => all.extend(whole(from)?..=whole(to)?),
            None => drop(all.insert(whole(part)?)),
        }
    }
    if all.is_empty() || all.len() > 10_000 {
        bail!("-seeds {given:?} names no seeds, or more than 10000");
    }
    Ok(all.into_iter().collect())
}

/// The task files asked for, by the name each gives itself: a file, names in the folder of tasks separated by
/// commas, or `all` for every task in it.
pub fn tasks(folder: &Path, given: &str) -> Result<Vec<(String, PathBuf)>> {
    let mut files: Vec<PathBuf> = if given == "all" {
        std::fs::read_dir(folder).with_context(|| format!("reading {}", folder.display()))?.flatten().map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect()
    } else {
        given.split(',').map(|one| if one.ends_with(".json") { PathBuf::from(one) } else { folder.join(format!("{one}.json")) }).collect()
    };
    files.sort();
    let mut found = Vec::new();
    for file in files {
        let task: Value = serde_json::from_slice(&std::fs::read(&file).with_context(|| format!("reading {}", file.display()))?).with_context(|| format!("{} is not JSON", file.display()))?;
        let name = task["name"].as_str().filter(|n| named(n)).with_context(|| format!("{} needs a \"name\" of lower-case letters, digits and hyphens", file.display()))?;
        if found.iter().any(|(other, _)| other == name) {
            bail!("two of the tasks are named {name}");
        }
        found.push((name.to_string(), file));
    }
    if found.is_empty() {
        bail!("there are no tasks in {}", folder.display());
    }
    Ok(found)
}

/// A set of episodes for one agent.
pub struct Round<'a> {
    pub tasks: &'a [(String, PathBuf)],
    pub seeds: &'a [u64],
    pub salt: &'a str,
    /// Episodes go to OUT/AGENT/TASK/SEED.
    pub out: &'a Path,
    pub budget: Budget,
    /// How many episodes run at once, each with a simulator of its own.
    pub parallel: usize,
    /// Run episodes again that are already there. Without it an episode with an `agent.json` is left as it is,
    /// however it ended, so that a round that was interrupted can be carried on and nothing is run twice unasked.
    pub again: bool,
}

/// Runs a round and says on standard error how each episode ended. Gives how many episodes it ran.
pub async fn run(shop: &Shop, agent: &Agent, round: &Round<'_>) -> Result<usize> {
    use futures_util::StreamExt;
    let folder = round.out.join(agent.folder());
    let mut jobs = Vec::new();
    for (name, file) in round.tasks {
        for seed in round.seeds {
            let out = folder.join(name).join(seed.to_string());
            if !round.again && out.join("agent.json").is_file() {
                eprintln!("{} {name} seed {seed}: already there, left as it is", agent.spec());
                continue;
            }
            jobs.push((name, file, *seed, out));
        }
    }
    let ran = jobs.len();
    futures_util::stream::iter(jobs).for_each_concurrent(round.parallel.max(1), |(name, file, seed, out)| async move {
        let record = episode(shop, agent, &Job { task: file, seed, salt: round.salt, out: &out }, &round.budget).await;
        let ended = &record["ended"];
        eprintln!("{} {name} seed {seed}: ended by {} after {} turns, {} calls and {} s{}", agent.spec(), ended["how"].as_str().unwrap_or("?"), record["turns"], record["tool_calls"], record["wall_seconds"], if ended["how"] == "error" { format!(": {}", ended["why"].as_str().unwrap_or_default()) } else { String::new() });
    }).await;
    Ok(ran)
}

/// What a report is asked for.
pub struct Asked<'a> {
    /// What in an account is averaged. `profit` stands in where an account has no number of this name.
    pub field: &'a str,
    /// The seed of the bootstrap: the same runs and the same seed give the same report.
    pub seed: u64,
    pub resamples: usize,
    /// An episode that ended on an error counts as zero. Otherwise it is left out of the means; it is listed either way.
    pub errors_zero: bool,
}

/// One episode as its folder gives it.
struct Seen {
    seed: u64,
    /// The number in its account, and the name it was found under.
    value: Option<(f64, String)>,
    /// How it ended by its `agent.json`; "unfinished" if it has none, which is an episode still running or one that was killed.
    how: String,
    why: String,
    record: Value,
}

/// One part of a path that is safe to join to a folder: letters, digits, dots, dashes and underscores, not starting with a dot.
fn plain(part: &str) -> bool {
    !part.is_empty() && part.len() <= 80 && !part.starts_with('.') && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

fn read_json(file: &Path) -> Value {
    std::fs::read(file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null)
}

/// The folders in a folder whose names are plain, in order.
fn folders(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir).into_iter().flatten().flatten().filter(|f| f.path().is_dir()).filter_map(|f| f.file_name().into_string().ok()).filter(|n| plain(n)).collect();
    names.sort();
    names
}

/// Every episode under a folder of runs, by agent and task, each task's in order of seed.
fn episodes(runs: &Path, field: &str) -> BTreeMap<String, BTreeMap<String, Vec<Seen>>> {
    let mut all = BTreeMap::new();
    for agent in folders(runs) {
        let mut tasks = BTreeMap::new();
        for task in folders(&runs.join(&agent)) {
            let mut seen: Vec<Seen> = folders(&runs.join(&agent).join(&task)).iter().filter_map(|name| {
                let (seed, dir) = (name.parse::<u64>().ok()?, runs.join(&agent).join(&task).join(name));
                let (score, record) = (read_json(&dir.join("score.json")), read_json(&dir.join("agent.json")));
                let value = [field, "profit"].into_iter().find_map(|f| Some((score[f].as_f64().filter(|v| v.is_finite())?, f.to_string())));
                let (how, why) = match record["ended"]["how"].as_str() {
                    Some(how) => (how.to_string(), record["ended"]["why"].as_str().unwrap_or_default().to_string()),
                    None => ("unfinished".to_string(), "the episode has no agent.json: it is still running, or was killed".to_string()),
                };
                Some(Seen { seed, value, how, why, record })
            }).collect();
            seen.sort_by_key(|e| e.seed);
            if !seen.is_empty() {
                tasks.insert(task, seen);
            }
        }
        if !tasks.is_empty() {
            all.insert(agent, tasks);
        }
    }
    all
}

/// SplitMix64, written out here so that a report's intervals do not change with a library's version.
struct Rng(u64);

impl Rng {
    /// A stream of its own for each thing an interval is drawn for, so that one agent's does not move when another is added.
    fn labelled(seed: u64, label: &str) -> Rng {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for b in label.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        Rng(h)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Six decimal places, and never -0.
fn tidy(x: f64) -> f64 {
    (x * 1e6).round() / 1e6 + 0.0
}

/// The 97.5th centile of Student's t: from the table up to 30 degrees of freedom, and beyond by the series in 1/df.
fn t975(df: usize) -> f64 {
    const TABLE: [f64; 30] = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042];
    match df {
        0 => f64::INFINITY,
        1..=30 => TABLE[df - 1],
        _ => {
            let (z, v) = (1.959_964_f64, df as f64);
            z + (z.powi(3) + z) / (4.0 * v) + (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * v * v)
        }
    }
}

/// The 95% interval for a mean by Student's t; None with fewer than two values.
pub fn t_interval(values: &[f64]) -> Option<(f64, f64)> {
    let n = values.len();
    if n < 2 {
        return None;
    }
    let m = mean(values);
    let half = t975(n - 1) * (values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt() / (n as f64).sqrt();
    Some((m - half, m + half))
}

/// The mean over groups of each group's mean, and the 2.5th and 97.5th centiles of that figure when the groups are
/// drawn again with replacement and, within each group drawn, its values are. None if there is nothing to average;
/// no interval if no resamples are asked for.
pub fn bootstrap(groups: &[Vec<f64>], seed: u64, label: &str, resamples: usize) -> Option<(f64, Option<(f64, f64)>)> {
    let groups: Vec<&Vec<f64>> = groups.iter().filter(|g| !g.is_empty()).collect();
    if groups.is_empty() {
        return None;
    }
    let point = groups.iter().map(|g| mean(g)).sum::<f64>() / groups.len() as f64;
    if resamples == 0 {
        return Some((point, None));
    }
    let mut rng = Rng::labelled(seed, label);
    let mut drawn: Vec<f64> = (0..resamples).map(|_| {
        (0..groups.len()).map(|_| {
            let g = groups[rng.below(groups.len())];
            (0..g.len()).map(|_| g[rng.below(g.len())]).sum::<f64>() / g.len() as f64
        }).sum::<f64>() / groups.len() as f64
    }).collect();
    drawn.sort_by(|a, b| a.total_cmp(b));
    let centile = |p: f64| {
        let at = p * (drawn.len() - 1) as f64;
        let (below, above) = (at.floor() as usize, at.ceil() as usize);
        drawn[below] + (drawn[above] - drawn[below]) * (at - below as f64)
    };
    Some((point, Some((centile(0.025), centile(0.975)))))
}

/// The report over a folder of runs laid out as `factory run` leaves it, AGENT/TASK/SEED. Nothing is left out
/// unsaid: an episode that ended on an error is counted as zero or left out of the means as asked, and listed
/// either way; one with no `agent.json` is listed as unfinished and is in no mean.
pub fn report(runs: &Path, asked: &Asked<'_>) -> Value {
    let all = episodes(runs, asked.field);
    // What an episode counts for: its number, zero if it ended on an error and errors count as zero, or nothing.
    let counted = |e: &Seen| match (&e.value, e.how.as_str()) {
        (_, "unfinished") => None,
        (Some((v, _)), how) if how != "error" => Some(*v),
        _ => asked.errors_zero.then_some(0.0),
    };
    let interval = |i: Option<(f64, f64)>| (json!(i.map(|i| tidy(i.0))), json!(i.map(|i| tidy(i.1))));
    let (mut agents, mut errored, mut unfinished, mut fields, mut limits) = (Vec::new(), Vec::new(), Vec::new(), BTreeMap::<String, u64>::new(), BTreeMap::<(u64, u64), u64>::new());
    for (agent, tasks) in &all {
        let (mut groups, mut rows, mut ended, mut usd, mut priced, mut episodes) = (Vec::new(), Vec::new(), BTreeMap::<&str, u64>::new(), 0.0, 0u64, 0u64);
        for (task, seen) in tasks {
            let values: Vec<f64> = seen.iter().filter_map(counted).collect();
            for e in seen {
                *ended.entry(e.how.as_str()).or_default() += 1;
                episodes += 1;
                // A scripted operator inside the simulator is held to no limits, whatever its record says they were.
                if let (Some(turns), Some(seconds)) = (e.record["budget"]["turns"].as_u64(), e.record["budget"]["seconds"].as_u64()) && e.record["kind"] != "baseline" {
                    *limits.entry((turns, seconds)).or_default() += 1;
                }
                if let Some(cost) = e.record["usd"].as_f64() {
                    (usd, priced) = (usd + cost, priced + 1);
                }
                if let Some((_, field)) = &e.value {
                    *fields.entry(field.clone()).or_default() += 1;
                }
                let which = json!({"agent": agent, "task": task, "seed": e.seed, "why": e.why});
                match e.how.as_str() {
                    "unfinished" => unfinished.push(which),
                    "error" => errored.push(which),
                    _ if e.value.is_none() => errored.push(json!({"agent": agent, "task": task, "seed": e.seed, "why": format!("its account has no number named {} or profit", asked.field)})),
                    _ => {}
                }
            }
            let (low, high) = interval(t_interval(&values));
            rows.push(json!({
                "task": task, "n": values.len(), "mean": if values.is_empty() { Value::Null } else { json!(tidy(mean(&values))) }, "low": low, "high": high,
                "episodes": seen.iter().map(|e| json!({"seed": e.seed, "value": e.value.as_ref().map(|v| v.0), "counted": counted(e), "ended": e.how, "turns": e.record["turns"], "tool_calls": e.record["tool_calls"], "usd": e.record["usd"], "wall_seconds": e.record["wall_seconds"]})).collect::<Vec<_>>(),
            }));
            groups.push(values);
        }
        let headline = bootstrap(&groups, asked.seed, agent, asked.resamples);
        let (low, high) = interval(headline.and_then(|h| h.1));
        let first = tasks.values().flatten().map(|e| &e.record).find(|r| r.is_object());
        agents.push(json!({
            "agent": agent, "spec": first.map(|r| &r["agent"]), "model": first.map(|r| &r["model"]), "harness": first.map(|r| &r["harness"]),
            "headline": {"mean": headline.map(|h| tidy(h.0)), "low": low, "high": high, "tasks": groups.iter().filter(|g| !g.is_empty()).count(), "episodes": groups.iter().map(Vec::len).sum::<usize>()},
            "episodes": episodes, "ended": ended, "usd": if priced > 0 { json!(tidy(usd)) } else { Value::Null }, "usd_known_for": priced, "tasks": rows,
        }));
    }
    // What would make these figures not figures of one test, said where it cannot be missed.
    let mut warnings = Vec::new();
    if limits.len() > 1 {
        let each: Vec<String> = limits.iter().map(|((turns, seconds), n)| format!("{n} under {turns} turns and {seconds} s")).collect();
        warnings.push(format!("The episodes were not all run under the same limits ({}), so their scores are not of the same test.", each.join(", ")));
    }
    if fields.len() > 1 {
        let each: Vec<String> = fields.iter().map(|(field, n)| format!("{n} as {field}")).collect();
        warnings.push(format!("The accounts do not all have a number named {} ({}), so numbers of different kinds are averaged together.", asked.field, each.join(", ")));
    }
    // Each two agents on the episodes both ran: the same task, the same seed and, where both say, the same salt.
    let mut paired = Vec::new();
    let names: Vec<&String> = all.keys().collect();
    for (i, a) in names.iter().enumerate() {
        for b in &names[i + 1..] {
            let (mut groups, mut higher, mut lower, mut equal) = (Vec::new(), 0u64, 0u64, 0u64);
            for (task, of_a) in &all[*a] {
                let Some(of_b) = all[*b].get(task) else { continue };
                let differences: Vec<f64> = of_a.iter().filter_map(|ea| {
                    let eb = of_b.iter().find(|eb| eb.seed == ea.seed)?;
                    let (sa, sb) = (&ea.record["salt_sha256"], &eb.record["salt_sha256"]);
                    if sa.is_string() && sb.is_string() && sa != sb {
                        return None;
                    }
                    Some(counted(ea)? - counted(eb)?)
                }).collect();
                for d in &differences {
                    *(if *d > 0.0 { &mut higher } else if *d < 0.0 { &mut lower } else { &mut equal }) += 1;
                }
                groups.push(differences);
            }
            let Some((point, drawn)) = bootstrap(&groups, asked.seed, &format!("{a}|{b}"), asked.resamples) else { continue };
            let (low, high) = interval(drawn);
            paired.push(json!({"a": a, "b": b, "mean_a_minus_b": tidy(point), "low": low, "high": high, "tasks": groups.iter().filter(|g| !g.is_empty()).count(), "pairs": groups.iter().map(Vec::len).sum::<usize>(), "a_higher": higher, "b_higher": lower, "equal": equal}));
        }
    }
    json!({
        "benchmark": "FactoryFactory", "harness": HARNESS, "field": {"asked_for": asked.field, "found_as": fields}, "errors_count_as_zero": asked.errors_zero, "warnings": warnings,
        "method": {
            "task": "For an agent and a task: the mean over seeds of the episodes' numbers, with the 95% interval for that mean by Student's t (none with one seed).",
            "headline": format!("For an agent: the mean over tasks of the task means. Its 95% interval is the 2.5th and 97.5th centiles of that figure over {} resamples that draw the tasks again with replacement and, within each task drawn, its seeds; with one task it says nothing of how tasks differ.", asked.resamples),
            "paired": "For two agents: on the episodes both ran (the same task, seed and salt), the first's number less the second's, averaged over seeds within a task and then over tasks, with an interval by the same bootstrap over the differences.",
            "errors": if asked.errors_zero { "An episode that ended on an error counts as zero." } else { "An episode that ended on an error is left out of every mean." },
            "unfinished": "An episode with no agent.json is in no mean.",
            "resamples": asked.resamples, "seed": asked.seed,
        },
        "agents": agents, "paired": paired, "errored": errored, "unfinished": unfinished,
    })
}

/// Where what was kept and what a replay gave are not the same, each place said as `status.jaw_mm: was 60.0, is now
/// 59.9`. A key that one of them lacks is a difference, and so is a list of another length.
fn differences(at: &str, was: &Value, now: &Value, found: &mut Vec<String>) {
    match (was, now) {
        (Value::Object(a), Value::Object(b)) => {
            for key in a.keys().chain(b.keys().filter(|key| !a.contains_key(*key))) {
                let inside = if at.is_empty() { key.clone() } else { format!("{at}.{key}") };
                match (a.get(key), b.get(key)) {
                    (Some(was), Some(now)) => differences(&inside, was, now, found),
                    (Some(was), None) => found.push(format!("{inside}: was {}, is not there now", short(&was.to_string(), 80))),
                    (_, now) => found.push(format!("{inside}: was not there, is now {}", short(&now.map(Value::to_string).unwrap_or_default(), 80))),
                }
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => a.iter().zip(b).enumerate().for_each(|(i, (was, now))| differences(&format!("{at}[{i}]"), was, now, found)),
        _ if was != now => found.push(format!("{}: was {}, is now {}", if at.is_empty() { "the answer" } else { at }, short(&was.to_string(), 80), short(&now.to_string(), 80))),
        _ => {}
    }
}

/// An answer as it is once written to a file and read back, which is what a kept one has been through: a number
/// read, written and read again is then compared with one that went the same way.
fn settled(said: &Value) -> Value {
    serde_json::from_str(&said.to_string()).unwrap_or_else(|_| said.clone())
}

/// The first few differences in words, and how many more there are.
fn few(found: &[String]) -> String {
    let more = found.len().saturating_sub(3);
    format!("{}{}", found.iter().take(3).cloned().collect::<Vec<_>>().join("; "), if more > 0 { format!("; and {more} more") } else { String::new() })
}

/// Replays one kept episode: starts a simulator as `factory run` does on the same task, seed and salt, asks for the
/// brief, has the scripted operator work the shift if the episode was a baseline's, makes again each call of the
/// transcript in its order with its arguments, and asks for the account. The brief, each call's answer and the
/// account are compared with what was kept, as JSON, key by key. A picture is compared apart from the answer it came
/// with, by the SHA-256 of the PNG's bytes, and a picture that differs is counted and is not a divergence: the same
/// physics drawn by another graphics driver need not give the same bytes. Nothing is written to the episode's
/// folder, and no model is asked anything.
///
/// Gives the outcome ("reproduced", "diverged", or "not replayed" with why) and what it rests on. An episode is not
/// replayed if its salt is not the one given, by the hash kept with it, or if it has no account to compare.
pub async fn replayed(shop: &Shop, kept: &Path, task: &Path, salt: &str, scripts: &Scripts) -> Value {
    let began = Instant::now();
    let mut entry = match replay_one(shop, kept, task, salt, scripts).await {
        Ok(entry) => entry,
        Err(e) => json!({"outcome": "not replayed", "why": format!("{e:#}")}),
    };
    entry["seconds"] = json!((began.elapsed().as_secs_f64() * 10.0).round() / 10.0);
    entry
}

async fn replay_one(shop: &Shop, kept: &Path, task: &Path, salt: &str, scripts: &Scripts) -> Result<Value> {
    let (record, account) = (read_json(&kept.join("agent.json")), read_json(&kept.join("score.json")));
    if !record.is_object() {
        bail!("it has no agent.json: it is still running, or was killed");
    }
    if record["salt_sha256"] != salted(salt).as_str() {
        bail!("it was run with a salt whose SHA-256 begins {}, and the salt given has one that begins {}; give its salt with -salt or ERRATA_FACTORY_SALT", record["salt_sha256"].as_str().unwrap_or("with nothing kept"), salted(salt));
    }
    if !account.is_object() {
        bail!("it has no score.json to compare an account with");
    }
    let seed = record["seed"].as_u64().context("its agent.json has no seed")?;
    // Whether this task and these scripts are the ones it ran on, as far as it says.
    let (mut warnings, ours) = (Vec::new(), ran_on(task, scripts));
    match record["ran_on"].as_object() {
        None => warnings.push("it keeps no hashes of the task's file and the simulator's scripts, so it cannot be told that these are the ones it ran on".to_string()),
        Some(theirs) => warnings.extend([("task_sha256", "the task's file"), ("factory_py_sha256", "factory.py"), ("cell_py_sha256", "cell.py")].iter().filter(|(key, _)| theirs.get(*key) != Some(&ours[*key])).map(|(_, what)| format!("{what} is not the one it ran on, by the hash kept with it"))),
    }
    if record["harness"] != HARNESS {
        warnings.push(format!("it was run by {}, and this is {HARNESS}", record["harness"].as_str().unwrap_or("a harness it does not name")));
    }
    let lines = lines(kept);
    // The simulator writes its pictures somewhere of this replay's own, gone when the replay is.
    let work = Private::new()?;
    let env = Environment::start_on(shop, &Job { task, seed, salt, out: &work.0.join("shift") }, scripts).await?;
    let brief = env.brief().await?;
    let brief_same = lines.iter().find_map(|line| line["brief"].as_str()).is_none_or(|told| told == brief);
    if let Some(name) = record["agent"].as_str().and_then(|agent| agent.strip_prefix("baseline:")) {
        // An operator the simulator did not have then is one it is asked for again now, and what came of it is in the account.
        let worked = env.baseline(name).await;
        if record["ended"]["how"] == "baseline" {
            worked?;
        }
    }
    let (mut calls, mut differing, mut first) = (0u64, 0u64, Value::Null);
    let (mut same, mut other, mut missing) = (0u64, 0u64, 0u64);
    for (at, line) in lines.iter().enumerate() {
        let Some(tool) = line["tool"].as_str() else { continue };
        calls += 1;
        // A call that was held back or came after the agent's time was up never reached the simulator.
        if !line["note"].is_null() {
            continue;
        }
        let called = env.shift.lock().await.call(line["who"].as_str().unwrap_or("agent"), tool, &line["args"]).await;
        if let Some(broken) = env.broken().await {
            bail!("the simulator stopped at call {calls} of the replay, {tool}: {broken}");
        }
        let mut found = Vec::new();
        differences("", &line["result"], &settled(&called.said), &mut found);
        if !found.is_empty() {
            differing += 1;
            if first.is_null() {
                first = json!({"call": calls, "line": at + 1, "tool": tool, "args": line["args"], "differences": found.len(), "differs": few(&found)});
            }
        }
        if let (Some(file), Some(now)) = (line["picture"].as_str().and_then(|p| p.strip_prefix("pictures/")).filter(|file| plain(file)), &called.picture) {
            match std::fs::read(kept.join("pictures").join(file)) {
                Ok(was) if sha256(&was) == sha256(now) => same += 1,
                Ok(_) => other += 1,
                Err(_) => missing += 1,
            }
        }
    }
    let mut found = Vec::new();
    differences("", &account, &settled(&env.score().await?), &mut found);
    let reproduced = brief_same && differing == 0 && found.is_empty();
    Ok(json!({
        "outcome": if reproduced { "reproduced" } else { "diverged" }, "kind": record["kind"], "calls": calls, "calls_that_differ": differing, "first_call_that_differs": first,
        "brief_same": brief_same, "account_same": found.is_empty(), "account_differences": found.len(), "account_differs": if found.is_empty() { Value::Null } else { json!(few(&found)) },
        "pictures": {"same": same, "differ": other, "not_kept": missing}, "warnings": warnings,
    }))
}

/// One line for an episode that was replayed: that it was reproduced, or where it first was not.
fn outcome(entry: &Value) -> String {
    let pictures = &entry["pictures"];
    let (same, other, missing) = (pictures["same"].as_u64().unwrap_or(0), pictures["differ"].as_u64().unwrap_or(0), pictures["not_kept"].as_u64().unwrap_or(0));
    let drawn = match (same + other + missing, other, missing) {
        (0, ..) => String::new(),
        (all, 0, 0) => format!("; its {all} picture{} the same to the byte", if all == 1 { "" } else { "s" }),
        (all, other, missing) => format!("; of its {all} picture{}, {other} not the same to the byte{}", if all == 1 { "" } else { "s" }, if missing > 0 { format!(" and {missing} not kept") } else { String::new() }),
    };
    let first = &entry["first_call_that_differs"];
    match entry["outcome"].as_str().unwrap_or_default() {
        "reproduced" if entry["kind"] == "baseline" && entry["calls"] == 0 => "reproduced: the scripted operator's shift came to the same account".to_string(),
        "reproduced" => format!("reproduced: {} calls and the account{drawn}", entry["calls"]),
        "diverged" if entry["brief_same"] == false => format!("diverged before the first call: the brief is not the one in the transcript{drawn}"),
        "diverged" if first.is_object() => format!("diverged at call {} ({}, line {} of the transcript): {}; {} of {} calls differ and the account {}{drawn}", first["call"], first["tool"].as_str().unwrap_or("?"), first["line"], first["differs"].as_str().unwrap_or_default(), entry["calls_that_differ"], entry["calls"], if entry["account_same"] == true { "is the same" } else { "differs" }),
        "diverged" if entry["kind"] == "baseline" && entry["calls"] == 0 => format!("diverged: the scripted operator's shift came to another account: {}", entry["account_differs"].as_str().unwrap_or_default()),
        "diverged" => format!("diverged in the account, after {} calls that were all answered the same: {}{drawn}", entry["calls"], entry["account_differs"].as_str().unwrap_or_default()),
        _ => format!("not replayed: {}", entry["why"].as_str().unwrap_or("it did not say why")),
    }
}

/// What `factory replay` is asked for.
pub struct Replay<'a> {
    /// A folder of runs as `factory run` leaves it, AGENT/TASK/SEED.
    pub runs: &'a Path,
    /// The agents, tasks and seeds to replay, where not all of them: an agent by its folder's name or as `-agent` names it.
    pub agents: Option<Vec<String>>,
    pub names: Option<Vec<String>>,
    pub seeds: Option<Vec<u64>>,
    /// The salt the runs were made with. An episode's own says only its hash.
    pub salt: &'a str,
    /// The tasks there are, each by its name and its file.
    pub tasks: &'a [(String, PathBuf)],
    pub scripts: &'a Scripts,
    /// How many simulators run at once.
    pub parallel: usize,
}

/// Replays every episode asked for, says each one's outcome on standard output as it is known and the count at the
/// end, and gives the whole as one JSON document. Nothing in the folder of runs is written to.
pub async fn replay(shop: &Shop, asked: &Replay<'_>) -> Value {
    use futures_util::StreamExt;
    let wanted = |agent: &str| asked.agents.as_ref().is_none_or(|agents| agents.iter().any(|a| a == agent || Agent::parse(a).is_ok_and(|parsed| parsed.folder() == agent)));
    let mut jobs = Vec::new();
    for agent in folders(asked.runs).into_iter().filter(|agent| wanted(agent)) {
        for task in folders(&asked.runs.join(&agent)).into_iter().filter(|task| asked.names.as_ref().is_none_or(|names| names.contains(task))) {
            for seed in folders(&asked.runs.join(&agent).join(&task)).iter().filter_map(|name| name.parse::<u64>().ok()).filter(|seed| asked.seeds.as_ref().is_none_or(|seeds| seeds.contains(seed))) {
                jobs.push((agent.clone(), task.clone(), seed));
            }
        }
    }
    jobs.sort();
    let mut entries: Vec<Value> = futures_util::stream::iter(jobs).map(|(agent, task, seed)| async move {
        let kept = asked.runs.join(&agent).join(&task).join(seed.to_string());
        let mut entry = match asked.tasks.iter().find(|(name, _)| *name == task) {
            Some((_, file)) => replayed(shop, &kept, file, asked.salt, asked.scripts).await,
            None => json!({"outcome": "not replayed", "why": format!("there is no task named {task} among the tasks given")}),
        };
        println!("{agent} {task} seed {seed}: {}", outcome(&entry));
        (entry["agent"], entry["task"], entry["seed"]) = (json!(agent), json!(task), json!(seed));
        entry
    }).buffer_unordered(asked.parallel.max(1)).collect().await;
    entries.sort_by_key(|e| (e["agent"].as_str().unwrap_or_default().to_string(), e["task"].as_str().unwrap_or_default().to_string(), e["seed"].as_u64()));
    // The count, for all of them and for each agent.
    let count = |of: &[&Value]| {
        let how = |outcome: &str| of.iter().filter(|e| e["outcome"] == outcome).count();
        let pictures = |key: &str| of.iter().filter_map(|e| e["pictures"][key].as_u64()).sum::<u64>();
        json!({"episodes": of.len(), "reproduced": how("reproduced"), "diverged": how("diverged"), "not_replayed": how("not replayed"), "pictures": {"same": pictures("same"), "differ": pictures("differ"), "not_kept": pictures("not_kept")},
            "episodes_with_a_picture_that_differs": of.iter().filter(|e| e["pictures"]["differ"].as_u64().is_some_and(|n| n > 0)).count()})
    };
    let mut agents = BTreeMap::<&str, Vec<&Value>>::new();
    for entry in &entries {
        agents.entry(entry["agent"].as_str().unwrap_or_default()).or_default().push(entry);
    }
    let (all, by_agent): (Value, BTreeMap<&str, Value>) = (count(&entries.iter().collect::<Vec<_>>()), agents.iter().map(|(agent, of)| (*agent, count(of))).collect());
    let mut warned = BTreeMap::<&str, u64>::new();
    for warning in entries.iter().flat_map(|e| e["warnings"].as_array().into_iter().flatten()).filter_map(Value::as_str) {
        *warned.entry(warning).or_default() += 1;
    }
    let said = |c: &Value| format!("{} of {} reproduced, {} diverged, {} not replayed", c["reproduced"], c["episodes"], c["diverged"], c["not_replayed"]);
    for (agent, c) in &by_agent {
        println!("{agent}: {}", said(c));
    }
    println!("{}; of the pictures, {} are the same to the byte, {} are not (in {} episodes) and {} were not kept", said(&all), all["pictures"]["same"], all["pictures"]["differ"], all["episodes_with_a_picture_that_differs"], all["pictures"]["not_kept"]);
    for (warning, episodes) in &warned {
        println!("warning, of {episodes} episode{}: {warning}", if *episodes == 1 { "" } else { "s" });
    }
    json!({
        "benchmark": "FactoryFactory", "harness": HARNESS, "runs": asked.runs, "salt_sha256": salted(asked.salt),
        "simulator": {"scripts_from": asked.scripts.from, "factory_py_sha256": sha256(asked.scripts.factory.as_bytes()), "cell_py_sha256": sha256(asked.scripts.cell.as_bytes())},
        "method": {
            "replay": "For an episode: a simulator started as `factory run` starts one on the episode's task, seed and salt; the brief asked for; for a baseline, the simulator's own operator of that name set to work the shift; each call of the transcript made again in its order with its arguments, but for those the transcript says never reached the simulator; then the account asked for.",
            "answers": "The brief is compared with the one in the transcript as text. Each call's answer is compared with the transcript's, and the account with score.json, as JSON: every key and every item, a number as the number it is once written to a file and read back. An episode is reproduced if all of them are the same.",
            "pictures": "A picture is compared by the SHA-256 of the PNG's bytes with the file the transcript names, and is counted apart: one that differs does not make an episode diverge.",
            "not_replayed": "An episode whose kept hash of the salt is not that of the salt given, or that has no agent.json or score.json, or whose task is not among those given, or whose simulator could not be started or stopped during the replay.",
        },
        "summary": all, "agents": by_agent, "warnings": warned.iter().map(|(warning, episodes)| json!({"warning": warning, "episodes": episodes})).collect::<Vec<_>>(), "episodes": entries,
    })
}
