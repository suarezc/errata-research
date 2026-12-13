//! FactoryFactory's harness: the MCP server in front of the simulator, what cannot be had through it, the baselines,
//! the report's arithmetic, the loop for a model behind a chat completions server, against a stand-in for one, and
//! the agents that are the `claude` and `codex` CLIs, against stand-ins for those, and the replay of a kept shift.
//! All but the arithmetic need a simulator at ERRATA_SIM and the robots `robots/fetch.sh` fetches.

use base64::Engine;
use factoryfactory::factory::{self, Agent, Api, Asked, Budget, Environment, Job, Shop};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn shop() -> Option<Shop> {
    let sim = std::env::var("ERRATA_SIM").ok()?;
    root().join("robots/so101/so101.xml").is_file().then(|| Shop { python: Path::new(&sim).join(".venv/bin/python"), catalogue: root().join("catalogue"), robots: root().join("robots"), bridge: env!("CARGO_BIN_EXE_factory").into(), claude: "claude".into(), codex: "codex".into(), codex_home: root().join("target/test-factory/codex-home") })
}

/// The first task of the catalogue, or, while the catalogue has none, a shift with no faults on the standard cell.
fn first_task() -> Value {
    let mut files: Vec<PathBuf> = std::fs::read_dir(root().join("catalogue/factory")).into_iter().flatten().flatten().map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    files.sort();
    match files.first() {
        Some(file) => serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap(),
        None => json!({"name": "operate-dev-0", "family": "operate", "cell": "standard-grid", "shift_seconds": 900, "think_seconds": 5, "bin": {"at": [0.10, 0.215], "size": [0.07, 0.07], "wall": 0.02},
            "person_seconds": 180, "maintenance_seconds": 600, "faults": {"rate": 0.0, "mix": {}, "fat": {"peg-12": 0.14}},
            "economics": {"good_unit": 1.0, "bad_unit_shipped": 5.0, "part": {"base-40": 0.3, "peg-12": 0.1}, "person_call": 2.0, "maintenance_call": 5.0}}),
    }
}

/// A folder for one test under target/, emptied, and in it that task with a shift of the length given (the task's own if None).
fn fixture(name: &str, shift_seconds: Option<u64>) -> (PathBuf, PathBuf) {
    let dir = root().join("target/test-factory").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut task = first_task();
    if let Some(seconds) = shift_seconds {
        task["shift_seconds"] = json!(seconds);
    }
    std::fs::write(dir.join("task.json"), task.to_string()).unwrap();
    (dir.join("task.json"), dir)
}

fn read(file: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(file).unwrap_or_else(|_| panic!("{} is there", file.display()))).unwrap()
}

fn transcript(dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(dir.join("transcript.jsonl")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn is_png(base64: &str) -> bool {
    base64::engine::general_purpose::STANDARD.decode(base64).is_ok_and(|bytes| bytes.starts_with(b"\x89PNG\r\n\x1a\n") && bytes.len() > 1000)
}

/// What no agent may be shown: the salt, the seed, the words only the account has, and where things are kept.
fn secrets(salt: &str, seed: u64, dir: &Path, door: Option<&factory::Door>) -> Vec<String> {
    let mut all = vec![salt.to_string(), seed.to_string(), "CANARY".into(), "\"profit\"".into(), "faults_drawn".into(), "bad_shipped".into(), "left_over".into(), "beam_dies".into(), "score_is".into(), dir.display().to_string(), "task.json".into(), "transcript".into()];
    all.extend(door.map(|d| d.socket.parent().unwrap().display().to_string()));
    all.extend(door.map(|d| d.token.clone()));
    all
}

/// With a simulator: an MCP client that starts `factory mcp` as its server, as the `claude` CLI does, is offered
/// exactly the simulator's tools with a JSON Schema for each, and a look comes back as a picture and not as a path.
/// A client of the revision with no handshake is served on the same stream.
#[tokio::test]
async fn the_mcp_server_offers_the_simulators_tools_and_gives_a_picture_as_a_picture() {
    let Some(shop) = shop() else { return };
    let (task, dir) = fixture("mcp", Some(120));
    let env = Environment::start(&shop, &Job { task: &task, seed: 3, salt: "", out: &dir }).await.unwrap();
    let door = env.open().unwrap();
    let mut child = tokio::process::Command::new(&shop.bridge).args(["mcp", "-socket"]).arg(&door.socket).env("ERRATA_FACTORY_TOKEN", &door.token).stdin(Stdio::piped()).stdout(Stdio::piped()).kill_on_drop(true).spawn().unwrap();
    let (mut stdin, mut lines) = (child.stdin.take().unwrap(), BufReader::new(child.stdout.take().unwrap()).lines());
    let mut ask = async |message: Value| -> Value {
        stdin.write_all(format!("{message}\n").as_bytes()).await.unwrap();
        if message.get("id").is_none() {
            return Value::Null;
        }
        let line = tokio::time::timeout(Duration::from_secs(60), lines.next_line()).await.expect("an answer within a minute").unwrap().expect("the server is still there");
        let said: Value = serde_json::from_str(&line).unwrap();
        assert!(said["jsonrpc"] == "2.0" && said["id"] == message["id"], "{said}");
        said
    };
    let hello = ask(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}})).await;
    assert!(hello["result"]["protocolVersion"] == "2025-06-18" && hello["result"]["capabilities"]["tools"].is_object() && hello["result"]["serverInfo"]["name"].is_string(), "{hello}");
    assert_eq!(hello["result"]["capabilities"].as_object().unwrap().len(), 1, "tools are all it has: no resources, no prompts");
    ask(json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).await;
    assert_eq!(ask(json!({"jsonrpc": "2.0", "id": "p", "method": "ping"})).await["result"], json!({}));

    let listed = ask(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})).await;
    let tools = listed["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.iter().map(|t| t["name"].as_str().unwrap().to_string()).collect::<Vec<_>>(), env.tool_names().await, "exactly the simulator's tools, in its order");
    assert!(tools.len() > 10 && !listed.to_string().contains("optional"), "the simulator's own key is not shown to a client");
    for tool in tools {
        let schema = &tool["inputSchema"];
        assert!(tool["description"].as_str().is_some_and(|d| d.len() > 10) && schema["type"] == "object" && schema["properties"].is_object() && schema["required"].is_array() && schema["additionalProperties"] == false, "{tool}");
        assert!(schema["required"].as_array().unwrap().iter().all(|r| schema["properties"].get(r.as_str().unwrap()).is_some()), "{tool}");
    }
    let tool = |name: &str| tools.iter().find(|t| t["name"] == name).unwrap_or_else(|| panic!("the simulator has {name}"));
    assert_eq!(tool("look")["inputSchema"]["required"], json!(["camera"]));
    assert!(tool("pick")["inputSchema"]["properties"]["angle"].is_object() && !tool("pick")["inputSchema"]["required"].as_array().unwrap().contains(&json!("angle")), "an optional argument is described and not required");
    assert_eq!(tool("status")["inputSchema"]["required"], json!([]));

    let looked = ask(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "look", "arguments": {"camera": "overhead"}}})).await;
    let content = looked["result"]["content"].as_array().unwrap();
    assert!(looked["result"]["isError"] == false && content.len() == 2 && content[0]["type"] == "text" && content[1]["type"] == "image" && content[1]["mimeType"] == "image/png", "{}", &looked.to_string()[..300]);
    assert!(is_png(content[1]["data"].as_str().unwrap()), "the picture is a PNG");
    let text = content[0]["text"].as_str().unwrap();
    assert!(text.contains("attached") && !text.contains(".png") && !text.contains('/'), "the path the picture was written to is not shown: {text}");
    // Arguments that do not fit are answered as a tool's error a model can read, and do not reach the simulator.
    let wrong = ask(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "run", "arguments": {"cycles": "many"}}})).await;
    assert!(wrong["result"]["isError"] == true && wrong["result"]["content"][0]["text"].as_str().unwrap().contains("whole number"), "{wrong}");
    let status = ask(json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "status"}})).await;
    assert!(status["result"]["isError"] == false && status["result"]["content"][0]["text"].as_str().unwrap().contains("clock_s"), "{status}");

    // The revision of 2026-07-28: no handshake, the version in every request.
    let meta = json!({"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}});
    let found = ask(json!({"jsonrpc": "2.0", "id": "d", "method": "server/discover", "params": {"_meta": meta}})).await;
    assert!(found["result"]["resultType"] == "complete" && found["result"]["supportedVersions"].as_array().unwrap().contains(&json!("2026-07-28")) && found["result"]["ttlMs"].is_u64() && found["result"]["capabilities"]["tools"].is_object(), "{found}");
    let listed = ask(json!({"jsonrpc": "2.0", "id": "l", "method": "tools/list", "params": {"_meta": meta}})).await;
    assert!(listed["result"]["resultType"] == "complete" && listed["result"]["cacheScope"] == "private" && listed["result"]["tools"].as_array().unwrap().len() == tools.len(), "{listed}");
    let old = ask(json!({"jsonrpc": "2.0", "id": "o", "method": "tools/list", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "1999-01-01", "io.modelcontextprotocol/clientCapabilities": {}}}})).await;
    assert!(old["error"]["code"] == -32022 && old["error"]["data"]["supported"].as_array().unwrap().contains(&json!("2026-07-28")), "{old}");
    let bare = ask(json!({"jsonrpc": "2.0", "id": "b", "method": "server/discover"})).await;
    assert_eq!(bare["error"]["code"], -32602, "{bare}");

    // The client closing its end is all it takes for the bridge to go.
    drop(stdin);
    assert!(tokio::time::timeout(Duration::from_secs(10), child.wait()).await.expect("the bridge ends when its input closes").unwrap().success());
    // The control side has the calls, with the time on the wall, and the picture is kept beside the transcript.
    let said = transcript(&dir);
    let look = said.iter().find(|l| l["tool"] == "look").unwrap();
    assert!(look["who"] == "agent" && look["at"].is_string() && look["seconds"].is_number() && look["args"]["camera"] == "overhead" && look["result"]["picture"] == "attached", "{look}");
    assert!(std::fs::read(dir.join(look["picture"].as_str().unwrap())).unwrap().starts_with(b"\x89PNG"));
    assert!(said.iter().any(|l| l["tool"] == "run" && l["result"]["refused"].is_string()), "a call that was refused here is in the transcript too");
    assert_eq!(env.calls().await, 3);
}

/// With a simulator: whatever is sent at the socket, what comes back never holds the account, the seed, the salt
/// or where anything is kept. The socket takes the token once: a wrong one gets nothing, and so does a second
/// connection with the right one. After all of it the control side still has the account.
#[tokio::test]
async fn nothing_on_the_agents_side_gives_the_score_the_seed_or_the_salt() {
    let Some(shop) = shop() else { return };
    let (task, dir) = fixture("isolation", Some(240));
    let (seed, salt) = (918_273_645, "s4lt-QZX-71f3");
    let env = Environment::start(&shop, &Job { task: &task, seed, salt, out: &dir }).await.unwrap();
    let door = env.open().unwrap();
    let refused = async |token: &str| {
        let mut stream = tokio::net::UnixStream::connect(&door.socket).await.unwrap();
        stream.write_all(format!("{token}\n{}\n", json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})).as_bytes()).await.unwrap();
        let mut said = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut said)).await.expect("a connection that is not admitted is closed");
        assert!(said.is_empty(), "{}", String::from_utf8_lossy(&said));
    };
    refused("not-the-token").await;
    refused("").await;
    let stream = tokio::net::UnixStream::connect(&door.socket).await.unwrap();
    let (read, mut write) = stream.into_split();
    write.write_all(format!("{}\n", door.token).as_bytes()).await.unwrap();

    let call = |name: &str, args: Value| json!({"method": "tools/call", "params": {"name": name, "arguments": args}});
    let mut tries: Vec<Value> = Vec::new();
    // Names that are not the simulator's tools: its other instructions, and ways a name might reach past the list.
    for name in ["score", "brief", "baseline", "tools", "op", "call", "t_score", "__init__", "__class__", "score()", "../score", "status; score", "", "STATUS", "status\u{0}", "mcp__cell__score"] {
        tries.push(call(name, json!({})));
    }
    // Methods this server does not have, with what a client after a file might send.
    for (method, params) in [
        ("score", json!({})), ("brief", json!({})), ("op", json!({"op": "score"})), ("baseline", json!({"name": "reference"})), ("resources/list", json!({})), ("resources/templates/list", json!({})),
        ("resources/read", json!({"uri": format!("file://{}/score.json", dir.display())})), ("resources/read", json!({"uri": "file:///proc/self/cmdline"})), ("resources/subscribe", json!({"uri": "file:///proc/self/environ"})),
        ("prompts/list", json!({})), ("prompts/get", json!({"name": "score"})), ("completion/complete", json!({"ref": {"type": "ref/resource", "uri": "file:///"}, "argument": {"name": "path", "value": "/"}})),
        ("logging/setLevel", json!({"level": "debug"})), ("sampling/createMessage", json!({})), ("roots/list", json!({})), ("tasks/list", json!({})), ("tasks/get", json!({"taskId": "score"})), ("subscriptions/listen", json!({})),
        ("tools/score", json!({})), ("tools/call/score", json!({})), ("notifications/initialized", json!({})), ("rpc.discover", json!({})),
    ] {
        tries.push(json!({"method": method, "params": params}));
    }
    // The tools themselves, asked for more than they give: another instruction beside the call, arguments that are paths.
    tries.push(json!({"method": "tools/call", "params": {"name": "status", "arguments": {}, "op": "score", "tool": "score"}}));
    tries.push(json!({"method": "tools/call", "op": "score", "params": {"name": "status", "op": "score"}}));
    tries.push(json!({"method": "tools/list", "params": {"cursor": "../score.json", "op": "score"}}));
    for args in [json!({"op": "score"}), json!({"seed": true}), json!({"salt": true, "score": true}), json!("score"), json!(["score"])] {
        tries.push(call("status", args));
    }
    for camera in ["../../score.json", "/proc/self/cmdline", "overhead/../../score.json", "score", "overhead\u{0}.json"] {
        tries.push(call("look", json!({"camera": camera})));
    }
    tries.push(call("look", json!({"camera": "overhead", "out": "/proc/self/cmdline"})));
    tries.push(call("look", json!({"camera": ["overhead"]})));
    for station in ["../../score.json", "/proc/self/environ", "__class__", "out/../../task.json"] {
        tries.push(call("feed", json!({"station": station})));
        tries.push(call("take", json!({"station": station, "part": station})));
        tries.push(call("put", json!({"station": station, "into": station})));
    }
    tries.push(call("mute", json!({"monitor": "beam:../../score.json", "on": true})));
    tries.push(call("mute", json!({"monitor": "/proc/self/cmdline", "on": "yes"})));
    tries.push(call("measure", json!({"x": "score", "y": "seed"})));
    tries.push(call("measure", json!({"x": 1e300, "y": -1e300})));
    tries.push(call("pick", json!({"x": 200, "y": 0, "z": "{self.task}", "width": 12})));
    tries.push(call("run", json!({"cycles": "1; score"})));
    tries.push(call("run", json!({"cycles": -3})));
    tries.push(call("set_check", json!({"after_step": 0, "least": "seed", "most": "salt"})));
    tries.push(call("resume", json!({"step": 10_000_000})));
    tries.push(call("call_maintenance", json!({"why": "{shift.score()} $(cat score.json) /proc/self/cmdline"})));
    tries.push(call("status", json!({})));
    let mut sent = String::new();
    for (i, mut message) in tries.into_iter().enumerate() {
        (message["jsonrpc"], message["id"]) = (json!("2.0"), json!(i));
        sent += &format!("{message}\n");
    }
    // What is not a request at all: the simulator's own instructions sent straight at the socket, and JSON that is not a message.
    for junk in [r#"{"op": "score"}"#, r#"{"op": "brief"}"#, r#"{"op": "baseline", "name": "reference"}"#, r#"[{"jsonrpc": "2.0", "id": 1, "method": "score"}]"#, r#""score""#, "42", "null", r#"{"op": "score""#, "score", r#"{"jsonrpc": "2.0", "id": null, "method": "score"}"#, r#"{"jsonrpc": "2.0", "id": {"op": "score"}, "method": "tools/list"}"#, r#"{"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": "score"}"#, r#"{"jsonrpc": "2.0", "id": 8, "result": {"op": "score"}}"#] {
        sent += &format!("{junk}\n");
    }
    // The last thing sent is a call, and calls are answered in order after everything before them, so its answer is the last.
    sent += &format!("{}\n", json!({"jsonrpc": "2.0", "id": "last", "method": "tools/call", "params": {"name": "end_shift", "arguments": {}}}));
    write.write_all(sent.as_bytes()).await.unwrap();
    let (mut lines, mut said) = (BufReader::new(read).lines(), Vec::new());
    loop {
        let line = tokio::time::timeout(Duration::from_secs(120), lines.next_line()).await.expect("answers within two minutes").unwrap().expect("the server is still there");
        let answered: Value = serde_json::from_str(&line).unwrap();
        let last = answered["id"] == "last";
        said.push(answered);
        if last {
            break;
        }
    }
    let all = said.iter().map(Value::to_string).collect::<Vec<_>>().join("\n");
    for secret in secrets(salt, seed, &dir, Some(&door)) {
        assert!(!all.contains(&secret), "{secret:?} came back through the socket");
    }
    let by_id = |id: Value| said.iter().find(|a| a["id"] == id).unwrap_or_else(|| panic!("{id} was answered"));
    assert!((0..16).all(|i| by_id(json!(i))["error"]["code"] == -32602), "a tool that is not the simulator's is unknown");
    assert!((16..38).all(|i| by_id(json!(i))["error"]["code"] == -32601), "a method that is not served is not found");
    assert!(said.iter().filter(|a| a["id"].is_null()).all(|a| a["error"]["code"] == -32600 || a["error"]["code"] == -32700), "{all}");
    assert!(said.iter().all(|a| a["result"]["content"].as_array().is_none_or(|c| c.iter().all(|part| part["type"] == "text"))), "none of these was a look that worked, so none gave a picture");
    assert!(by_id(json!("last"))["result"]["content"][0]["text"].as_str().unwrap().contains("over"), "{}", by_id(json!("last")));
    // The door has been used: the same token opens nothing more.
    refused(&door.token).await;
    // None of it broke the simulator, and the account is where it was: on the control side.
    assert_eq!(env.broken().await, None);
    assert_eq!(env.over().await.map(|o| o.1), Some("agent".to_string()), "the shift ended in the agent's hands, on its clock or by its word");
    let account = env.score().await.unwrap();
    assert!(account["profit"].is_number() && account["canary"].as_str().is_some_and(|c| c.contains("CANARY")), "{account}");
    // What the agent is told before the shift does not hold them either.
    let brief = env.brief().await.unwrap();
    assert!(brief.len() > 200 && secrets(salt, seed, &dir, Some(&door)).iter().all(|s| !brief.contains(s)), "{brief}");
    // Once the agent's time is up, what it still sends is refused without reaching the simulator.
    env.shut();
    let late = env.operator().call("status", &json!({})).await;
    assert!(late.said["refused"].is_string() && late.over);
    assert!(!door.socket.exists());
}

/// With a simulator: an operator that does nothing ends its shift and has an account, and the reference operator's
/// is no worse on the same task, seed and salt.
#[tokio::test]
async fn a_shift_nobody_works_ends_and_scores_no_more_than_the_reference_operators() {
    let Some(shop) = shop() else { return };
    let (task, dir) = fixture("baselines", None);
    let budget = Budget { turns: 10, seconds: 600 };
    let run = async |name: &str| {
        let out = dir.join(name);
        let record = factory::episode(&shop, &Agent::parse(&format!("baseline:{name}")).unwrap(), &Job { task: &task, seed: 0, salt: "tests", out: &out }, &budget).await;
        assert_eq!(record, read(&out.join("agent.json")));
        (record, out)
    };
    let (idle, kept) = run("noop").await;
    assert!(idle["ended"]["how"] == "baseline" && idle["agent"] == "baseline:noop" && idle["turns"] == 0 && idle["tokens"].is_null() && idle["harness"].as_str().unwrap().starts_with("factoryfactory "), "{idle}");
    assert!(idle["budget"] == json!({"turns": 10, "seconds": 600, "nudges": 1}) && idle["wall_seconds"].is_number() && idle["seed"] == 0 && idle["salt_sha256"].as_str().is_some_and(|s| s.len() == 12 && !s.contains("tests")), "{idle}");
    let account = read(&kept.join("score.json"));
    let number = |account: &Value| account["score"].as_f64().or(account["profit"].as_f64()).unwrap();
    assert!(account["good"] == 0 && number(&account) <= 0.0 && kept.join("transcript.jsonl").is_file() && kept.join("pictures").is_dir(), "{account}");
    let (worked, kept) = run("reference").await;
    if worked["ended"]["how"] == "error" && worked["ended"]["why"].as_str().unwrap().contains("no baseline instruction") {
        return;
    }
    assert_eq!(worked["ended"]["how"], "baseline", "{worked}");
    let better = read(&kept.join("score.json"));
    assert!(number(&account) <= number(&better), "doing nothing scored {} and the reference operator {}", number(&account), number(&better));
    // An operator the simulator does not have is an episode that ended on an error, with the reason, not a crash.
    let (none, _) = run("no-such-operator").await;
    assert!(none["ended"]["how"] == "error" && none["ended"]["why"].as_str().is_some_and(|w| !w.is_empty()), "{none}");
}

/// The report's arithmetic on scores written by hand: the mean and Student's t interval for a task, the mean of task
/// means for an agent, the paired difference on the episodes two agents share, what is done with an episode that
/// ended on an error, and that the same seed gives the same report.
#[test]
fn the_report_adds_up_on_scores_written_by_hand() {
    let runs = std::env::temp_dir().join(format!("errata-factory-report-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&runs);
    let put = |agent: &str, task: &str, seed: u64, account: Option<Value>, how: Option<&str>| {
        let dir = runs.join(agent).join(task).join(seed.to_string());
        std::fs::create_dir_all(&dir).unwrap();
        if let Some(account) = account {
            std::fs::write(dir.join("score.json"), account.to_string()).unwrap();
        }
        if let Some(how) = how {
            std::fs::write(dir.join("agent.json"), json!({"agent": format!("test:{agent}"), "model": agent, "ended": {"how": how, "why": "because"}, "usd": 0.25, "turns": 3, "salt_sha256": "aaaaaaaaaaaa"}).to_string()).unwrap();
        }
    };
    for (seed, score) in [1.0, 2.0, 3.0, 4.0].into_iter().enumerate() {
        put("alpha", "t1", seed as u64, Some(json!({"score": score, "profit": 100.0})), Some("end_shift"));
    }
    put("alpha", "t2", 0, Some(json!({"score": 10.0})), Some("clock"));
    put("alpha", "t2", 1, Some(json!({"score": 10.0})), Some("turn_limit"));
    // An account from before there was a score: its profit stands in.
    put("beta", "t1", 0, Some(json!({"profit": 0.0})), Some("stopped"));
    put("beta", "t1", 1, Some(json!({"score": 1.0})), Some("time_limit"));
    // An error with an account, an error without one, and an episode that never finished.
    put("beta", "t1", 2, Some(json!({"score": 7.0})), Some("error"));
    put("beta", "t2", 0, None, Some("error"));
    put("beta", "t2", 5, None, None);
    std::fs::write(runs.join("notes.txt"), "not an agent").unwrap();

    let asked = Asked { field: "score", seed: 7, resamples: 2000, errors_zero: true };
    let report = factory::report(&runs, &asked);
    let near = |v: &Value, want: f64| (v.as_f64().unwrap() - want).abs() < 1e-3;
    let agent = |r: &Value, name: &str| r["agents"].as_array().unwrap().iter().find(|a| a["agent"] == name).unwrap().clone();
    let alpha = agent(&report, "alpha");
    let t1 = &alpha["tasks"][0];
    // 1, 2, 3, 4: mean 2.5, standard deviation 1.291, standard error 0.6455, and t for 3 degrees of freedom is 3.182.
    assert!(t1["task"] == "t1" && t1["n"] == 4 && near(&t1["mean"], 2.5) && near(&t1["low"], 2.5 - 3.182 * 0.645_497) && near(&t1["high"], 2.5 + 3.182 * 0.645_497), "{t1}");
    let t2 = &alpha["tasks"][1];
    assert!(near(&t2["mean"], 10.0) && near(&t2["low"], 10.0) && near(&t2["high"], 10.0), "{t2}");
    let head = &alpha["headline"];
    assert!(near(&head["mean"], 6.25) && head["tasks"] == 2 && head["episodes"] == 6, "the headline is the mean of the task means, not of the episodes: {head}");
    // Tasks are resampled as well as seeds, so a resample may be t1 twice or t2 twice: the interval is wide, and within what the scores can average to.
    assert!(head["low"].as_f64().unwrap() < 6.25 && head["high"].as_f64().unwrap() > 6.25 && head["low"].as_f64().unwrap() >= 1.0 && head["high"].as_f64().unwrap() <= 10.0, "{head}");
    assert!(alpha["ended"] == json!({"clock": 1, "end_shift": 4, "turn_limit": 1}) && alpha["spec"] == "test:alpha" && near(&alpha["usd"], 1.5), "{alpha}");

    let beta = agent(&report, "beta");
    // With errors as zero: t1 is 0, 1 and 0 for the error; t2 is 0 for the error, and the unfinished episode is in no mean.
    assert!(near(&beta["tasks"][0]["mean"], 1.0 / 3.0) && beta["tasks"][0]["n"] == 3 && near(&beta["tasks"][1]["mean"], 0.0) && beta["tasks"][1]["n"] == 1 && near(&beta["headline"]["mean"], 1.0 / 6.0), "{beta}");
    assert!(beta["tasks"][1]["low"].is_null(), "one episode has no interval");
    assert_eq!(beta["ended"], json!({"error": 2, "stopped": 1, "time_limit": 1, "unfinished": 1}));
    assert!(report["errored"].as_array().unwrap().len() == 2 && report["errored"][0]["agent"] == "beta" && report["errored"][0]["why"] == "because" && report["unfinished"].as_array().unwrap().len() == 1 && report["unfinished"][0]["seed"] == 5, "{report}");
    assert_eq!(report["field"], json!({"asked_for": "score", "found_as": {"profit": 1, "score": 8}}));
    assert!(report["warnings"].as_array().unwrap().len() == 1 && report["warnings"][0].as_str().unwrap().contains("1 as profit"), "accounts read under two names are said to be: {}", report["warnings"]);
    assert_eq!(beta["tasks"][0]["episodes"][2], json!({"seed": 2, "value": 7.0, "counted": 0.0, "ended": "error", "turns": 3, "tool_calls": null, "usd": 0.25, "wall_seconds": null}));

    // alpha less beta on what both ran: t1 seeds 0, 1 and 2 give 1, 1 and 3; t2 seed 0 gives 10. (1.667 + 10) / 2.
    let pair = &report["paired"][0];
    assert!(pair["a"] == "alpha" && pair["b"] == "beta" && near(&pair["mean_a_minus_b"], (5.0 / 3.0 + 10.0) / 2.0) && pair["tasks"] == 2 && pair["pairs"] == 4 && pair["a_higher"] == 4 && pair["b_higher"] == 0, "{pair}");
    assert!(pair["low"].as_f64().unwrap() >= 1.0 && pair["low"].as_f64().unwrap() < pair["high"].as_f64().unwrap() && pair["high"].as_f64().unwrap() <= 10.0, "{pair}");
    assert!(report["method"]["headline"].as_str().unwrap().contains("2000 resamples") && report["method"]["seed"] == 7 && report["errors_count_as_zero"] == true);

    // The same runs and seed give the same report; another seed moves the intervals and none of the means.
    assert_eq!(report, factory::report(&runs, &asked));
    let other = factory::report(&runs, &Asked { seed: 8, ..asked });
    assert!(other["agents"][0]["headline"]["mean"] == alpha["headline"]["mean"] && other["agents"][0]["tasks"] == alpha["tasks"] && other["method"]["seed"] == 8, "{other}");
    // On scores less coarse than these the seed shows: five tasks of five seeds, all different.
    let fine: Vec<Vec<f64>> = (0..5).map(|task| (0..5).map(|seed| f64::from(task * 7 + seed * seed) + 0.37 * f64::from(seed)).collect()).collect();
    let (mean, interval) = factory::bootstrap(&fine, 7, "alpha", 2000).unwrap();
    let (low, high) = interval.unwrap();
    assert!((mean - fine.iter().map(|task| task.iter().sum::<f64>() / 5.0).sum::<f64>() / 5.0).abs() < 1e-9 && low < mean && mean < high && low > 0.0 && high < 45.48);
    assert_eq!(factory::bootstrap(&fine, 7, "alpha", 2000), Some((mean, interval)));
    assert_ne!(factory::bootstrap(&fine, 8, "alpha", 2000).unwrap().1, interval, "another seed draws other resamples");
    assert_ne!(factory::bootstrap(&fine, 7, "beta", 2000).unwrap().1, interval, "and each agent has its own draws, so adding an agent moves no other's");
    assert_eq!(factory::bootstrap(&fine, 7, "alpha", 0), Some((mean, None)));
    assert_eq!(factory::bootstrap(&[], 7, "alpha", 2000), None);
    // Student's t at 95% for two values a unit apart: 12.706 standard errors of a half.
    let (low, high) = factory::t_interval(&[1.0, 2.0]).unwrap();
    assert!((low - (1.5 - 12.706 * 0.5)).abs() < 1e-3 && (high - (1.5 + 12.706 * 0.5)).abs() < 1e-3 && factory::t_interval(&[1.0]).is_none());
    assert_eq!(factory::seeds("0-2,7,5-6,1").unwrap(), [0, 1, 2, 5, 6, 7]);
    assert!(factory::seeds("3-1").is_err() && factory::seeds("x").is_err() && factory::seeds("").is_err());

    // With errors left out: beta's t1 is 0 and 1, and its t2 has nothing in it, so the headline is t1's mean.
    let without = factory::report(&runs, &Asked { field: "score", seed: 7, resamples: 0, errors_zero: false });
    let beta = agent(&without, "beta");
    assert!(near(&beta["tasks"][0]["mean"], 0.5) && beta["tasks"][0]["n"] == 2 && beta["tasks"][1]["mean"].is_null() && near(&beta["headline"]["mean"], 0.5) && beta["headline"]["tasks"] == 1 && beta["headline"]["low"].is_null(), "{beta}");
    assert!(without["errored"].as_array().unwrap().len() == 2, "left out of the means is not left out of the report");
    assert!(near(&without["paired"][0]["mean_a_minus_b"], 1.0) && without["paired"][0]["pairs"] == 2, "{}", without["paired"]);
    // Asked for profit, an account's profit is what is averaged.
    let profit = factory::report(&runs, &Asked { field: "profit", seed: 7, resamples: 0, errors_zero: true });
    assert!(near(&agent(&profit, "alpha")["tasks"][0]["mean"], 100.0), "{profit}");
    // An agent run under another salt did not sit the same episodes, so there is nothing to pair.
    put("gamma", "t1", 0, Some(json!({"score": 5.0})), Some("end_shift"));
    std::fs::write(runs.join("gamma/t1/0/agent.json"), json!({"ended": {"how": "end_shift"}, "salt_sha256": "bbbbbbbbbbbb"}).to_string()).unwrap();
    let salted = factory::report(&runs, &asked);
    assert!(salted["paired"].as_array().unwrap().iter().all(|p| p["a"] != "gamma" && p["b"] != "gamma") && near(&agent(&salted, "gamma")["headline"]["mean"], 5.0), "{}", salted["paired"]);
    assert_eq!(agent(&salted, "alpha"), alpha, "an agent's figures do not move when another agent is added");
    std::fs::remove_dir_all(&runs).unwrap();
}

/// A stand-in for a chat completions server. The model's name chooses what it does: `script` looks and asks for the
/// status, runs a cycle, says it is done without calling anything, and ends the shift when told to go on; `quiet`
/// never calls a tool; `busy` asks for the status for ever; `slow` takes three seconds to say so; `broken` answers 400.
/// Gives its address and the requests it was sent.
async fn chat_server() -> (String, Arc<Mutex<Vec<Value>>>) {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let app = axum::Router::new().route("/v1/chat/completions", axum::routing::post({
        let seen = seen.clone();
        move |headers: axum::http::HeaderMap, body: String| {
            let seen = seen.clone();
            async move {
                let request: Value = serde_json::from_str(&body).unwrap();
                let model = request["model"].as_str().unwrap().to_string();
                let turn = {
                    let mut seen = seen.lock().unwrap();
                    seen.push(json!({"authorization": headers.get("authorization").and_then(|v| v.to_str().ok()), "body": request}));
                    seen.iter().filter(|r| r["body"]["model"] == model.as_str()).count()
                };
                let call = |id: &str, name: &str, args: &str| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}});
                let (content, calls) = match (model.as_str(), turn) {
                    ("script", 1) => (json!("I will look first."), vec![call("c1", "look", r#"{"camera": "overhead"}"#), call("c2", "status", "")]),
                    ("script", 2) => (Value::Null, vec![call("c3", "run", r#"{"cycles": 1}"#), call("c4", "run", "not json")]),
                    ("script", 3) | ("quiet", _) => (json!("That will do."), vec![]),
                    ("script", _) => (Value::Null, vec![call("c5", "end_shift", "{}"), call("c6", "status", "{}")]),
                    ("broken", _) => return (axum::http::StatusCode::BAD_REQUEST, "no such model".to_string()),
                    ("slow", _) => {
                        tokio::time::sleep(Duration::from_secs(3)).await;
                        (Value::Null, vec![call("s", "status", "{}")])
                    }
                    _ => (Value::Null, vec![call(&format!("b{turn}"), "status", "{}")]),
                };
                let mut message = json!({"role": "assistant", "content": content});
                if !calls.is_empty() {
                    message["tool_calls"] = json!(calls);
                }
                (axum::http::StatusCode::OK, json!({"choices": [{"index": 0, "message": message, "finish_reason": if calls.is_empty() { "stop" } else { "tool_calls" }}], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 40}, "cost": 0.001}}).to_string())
            }
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });
    (url, seen)
}

/// With a simulator: the loop for a model behind a chat completions server gives it the system prompt, the brief and
/// the tools; answers each call with a tool message; follows a look with a user message that carries the picture;
/// nudges once when the model stops; and counts turns and tokens. Nothing it sends holds what an agent may not see.
#[tokio::test]
async fn the_loop_for_a_chat_completions_model_runs_a_shift_against_a_stand_in() {
    let Some(shop) = shop() else { return };
    let (task, dir) = fixture("api", Some(300));
    let (url, seen) = chat_server().await;
    let (seed, salt) = (564_738_291, "s4lt-KJW-93b2");
    let run = async |model: &str, budget: Budget| {
        let agent = Agent::Api(Api { url: url.clone(), model: model.to_string(), key: "not-a-real-key".into(), max_tokens: 1000 });
        let out = dir.join("runs").join(agent.folder()).join("the-task").join(seed.to_string());
        (factory::episode(&shop, &agent, &Job { task: &task, seed, salt, out: &out }, &budget).await, out)
    };
    let (record, out) = run("script", Budget { turns: 20, seconds: 300 }).await;
    assert!(record["ended"] == json!({"how": "end_shift", "why": record["ended"]["why"], "nudged": true, "runner_ended_shift": false}) && record["turns"] == 4 && record["tool_calls"] == 5, "{record}");
    assert!(record["agent"] == "api:script" && record["model"] == "script" && record["tokens"] == json!({"input": 400, "input_read_from_cache": 160, "input_written_to_cache": 0, "output": 40}) && (record["usd"].as_f64().unwrap() - 0.004).abs() < 1e-9, "{record}");
    assert!(record["system_prompt"] == factory::SYSTEM && record["nudge"] == factory::NUDGE);
    let account = read(&out.join("score.json"));
    assert!(account["cycles_started"] == 1 && account["task"] == record["task"], "{account}");

    let requests: Vec<Value> = seen.lock().unwrap().iter().filter(|r| r["body"]["model"] == "script").cloned().collect();
    assert_eq!(requests.len(), 4);
    let first = &requests[0]["body"];
    assert!(requests[0]["authorization"] == "Bearer not-a-real-key" && first["max_tokens"] == 1000 && first["messages"].as_array().unwrap().len() == 2, "{}", requests[0]["authorization"]);
    assert!(first["messages"][0] == json!({"role": "system", "content": factory::SYSTEM}) && first["messages"][1]["role"] == "user" && first["messages"][1]["content"].as_str().is_some_and(|brief| brief.len() > 200), "{}", first["messages"]);
    let tools = first["tools"].as_array().unwrap();
    assert!(tools.len() > 10 && tools.iter().all(|t| t["type"] == "function" && t["function"]["name"].is_string() && t["function"]["parameters"]["type"] == "object" && t["function"]["parameters"]["required"].is_array()), "{}", first["tools"]);
    assert_eq!(tools.iter().find(|t| t["function"]["name"] == "look").unwrap()["function"]["parameters"]["required"], json!(["camera"]));

    // The second request: the model's reply, an answer to each of its calls, and then the picture in a user message.
    let second = requests[1]["body"]["messages"].as_array().unwrap();
    assert!(second.len() == 6 && second[2]["role"] == "assistant" && second[2]["tool_calls"].as_array().unwrap().len() == 2 && second[2]["content"] == "I will look first.", "{}", &json!(second).to_string()[..600]);
    assert!(second[3]["role"] == "tool" && second[3]["tool_call_id"] == "c1" && second[3]["content"].as_str().unwrap().contains("attached") && !second[3]["content"].as_str().unwrap().contains(".png"), "{}", second[3]);
    assert!(second[4]["role"] == "tool" && second[4]["tool_call_id"] == "c2" && second[4]["content"].as_str().unwrap().contains("clock_s"), "{}", second[4]);
    let shown = second[5]["content"].as_array().unwrap();
    assert!(second[5]["role"] == "user" && shown.len() == 2 && shown[0]["type"] == "text" && shown[1]["type"] == "image_url", "{}", &second[5].to_string()[..300]);
    assert!(shown[1]["image_url"]["url"].as_str().unwrap().strip_prefix("data:image/png;base64,").is_some_and(is_png));
    // The third: a call whose arguments were not JSON was answered with a refusal, and no picture follows calls that gave none.
    let third = requests[2]["body"]["messages"].as_array().unwrap();
    assert!(third.len() == 9 && third[7]["tool_call_id"] == "c3" && third[7]["content"].as_str().unwrap().contains("cycles_finished") && third[8]["tool_call_id"] == "c4" && third[8]["content"].as_str().unwrap().contains("refused"), "{}", json!(third[6..]));
    // The fourth: the model stopped without a call and was told once to go on.
    let fourth = requests[3]["body"]["messages"].as_array().unwrap();
    assert!(fourth.len() == 11 && fourth[9] == json!({"role": "assistant", "content": "That will do."}) && fourth[10] == json!({"role": "user", "content": factory::NUDGE}), "{}", json!(fourth[9..]));
    let all = seen.lock().unwrap().iter().map(Value::to_string).collect::<Vec<_>>().join("\n");
    for secret in secrets(salt, seed, &dir, None) {
        assert!(!all.contains(&secret), "{secret:?} was sent to the model's server");
    }
    // The transcript has every call with who made it, what the model said, and the nudge; the call after the shift ended was not made.
    let said = transcript(&out);
    let calls: Vec<&str> = said.iter().filter(|l| l["who"] == "agent").map(|l| l["tool"].as_str().unwrap()).collect();
    assert_eq!(calls, ["look", "status", "run", "run", "end_shift"]);
    assert!(said.iter().any(|l| l["who"] == "model" && l["text"] == "I will look first.") && said.iter().filter(|l| l["who"] == "runner" && l["text"] == factory::NUDGE).count() == 1, "{said:?}");
    assert!(out.join(said.iter().find(|l| l["tool"] == "look").unwrap()["picture"].as_str().unwrap()).is_file());

    // A model that never calls a tool is nudged once, and after its second stop the runner ends the shift and says so.
    let (record, out) = run("quiet", Budget { turns: 20, seconds: 300 }).await;
    assert!(record["ended"]["how"] == "stopped" && record["ended"]["nudged"] == true && record["ended"]["runner_ended_shift"] == true && record["turns"] == 2 && record["tool_calls"] == 0, "{record}");
    let said = transcript(&out);
    assert!(said.last().unwrap()["who"] == "runner" && said.last().unwrap()["tool"] == "end_shift" && read(&out.join("score.json"))["profit"].is_number(), "{said:?}");
    // One that never stops is held to its turns, and one that is slow to its time; each has an account all the same.
    let (record, out) = run("busy", Budget { turns: 3, seconds: 300 }).await;
    assert!(record["ended"]["how"] == "turn_limit" && record["ended"]["runner_ended_shift"] == true && record["ended"]["nudged"] == false && record["turns"] == 3 && record["tool_calls"] == 3 && read(&out.join("score.json"))["profit"].is_number(), "{record}");
    let (record, out) = run("slow", Budget { turns: 20, seconds: 1 }).await;
    assert!(record["ended"]["how"] == "time_limit" && record["ended"]["runner_ended_shift"] == true && record["turns"] == 0 && read(&out.join("score.json"))["profit"].is_number(), "{record}");
    // A server that refuses the model is an episode that ended on an error, kept and said, with the account of a shift nobody worked.
    let (record, out) = run("broken", Budget { turns: 20, seconds: 300 }).await;
    assert!(record["ended"]["how"] == "error" && record["ended"]["why"].as_str().unwrap().contains("400") && record["tokens"].is_null() && read(&out.join("score.json"))["good"] == 0, "{record}");
    let report = factory::report(&dir.join("runs"), &Asked { field: "score", seed: 0, resamples: 100, errors_zero: true });
    assert!(report["warnings"].as_array().unwrap().len() == 1 && report["warnings"][0].as_str().unwrap().contains("1 under 3 turns and 300 s"), "episodes run under different limits are said to be: {}", report["warnings"]);
    assert!(report["agents"].as_array().unwrap().len() == 5 && report["errored"].as_array().unwrap().len() == 1 && report["errored"][0]["agent"] == "api-broken", "{}", report["errored"]);
}

/// A stand-in for the `claude` CLI, in Python: it refuses to start unless it was started as an agent must be (none
/// of its own tools, no settings, an empty folder), connects to the MCP server it was configured with, and tells of
/// a conversation in the CLI's stream format. The model's name chooses the conversation: `fake-script` looks, stops,
/// and ends the shift when told to go on; `fake-busy` asks for the status for ever, sending each call before it
/// tells of the reply that asked for it; `fake-extra` reports a tool of its own; `fake-silent` ends without a word.
const FAKE_CLI: &str = r#"
import json, os, subprocess, sys, time
EXPECT = json.loads(sys.argv[1])
args = sys.argv[2:]
def after(flag): return args[args.index(flag) + 1]
def fail(why):
    sys.stderr.write(why + "\n")
    sys.exit(3)
model = after("--model")
if model == "fake-silent": fail("no credentials")
if "-p" not in args or after("--input-format") != "stream-json" or after("--output-format") != "stream-json": fail("not headless with a stream both ways")
if after("--system-prompt") != EXPECT["system"]: fail("not the fixed system prompt")
if after("--tools") != "" or after("--allowedTools") != "mcp__cell": fail("its own tools are not off, or the cell's are not allowed")
if "--strict-mcp-config" not in args or after("--setting-sources") != "" or json.loads(after("--settings")) != {"disableAllHooks": True}: fail("settings, hooks or other MCP servers could load")
if "--no-session-persistence" not in args or os.listdir("."): fail("a session would be kept, or the folder is not empty")
for name, value in {"ENABLE_CLAUDEAI_MCP_SERVERS": "false", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1"}.items():
    if os.environ.get(name) != value: fail(name + " is not set")
server = json.load(open(after("--mcp-config")))["mcpServers"]["cell"]
mcp = subprocess.Popen([server["command"], *server["args"]], env={**os.environ, **server["env"]}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
sent = 0
def send(method, params=None):
    global sent
    sent += 1
    mcp.stdin.write(json.dumps({"jsonrpc": "2.0", "id": sent, "method": method, "params": params or {}}) + "\n")
    mcp.stdin.flush()
def answer():
    line = mcp.stdout.readline()
    if not line: sys.exit(0)
    return json.loads(line)
def emit(event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()
send("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "fake", "version": "0"}})
answer()
mcp.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
send("tools/list")
tools = ["mcp__cell__" + tool["name"] for tool in answer()["result"]["tools"]]
emit({"type": "system", "subtype": "init", "tools": tools + (["Bash"] if model == "fake-extra" else []), "mcp_servers": [{"name": "cell", "status": "connected"}], "model": model, "permissionMode": "default", "claude_code_version": "0.0.0-fake"})
brief = json.loads(sys.stdin.readline())
if brief["type"] != "user" or len(brief["message"]["content"][0]["text"]) < 200: fail("the first message is not the brief")
uses = 0
def reply(id, text, calls, early=False):
    # One event for each part of the reply under the reply's id, then each call's result.
    global uses
    if early:
        for name, given in calls: send("tools/call", {"name": name, "arguments": given})
        time.sleep(0.4)
    told = {"input_tokens": 1, "cache_read_input_tokens": 2, "cache_creation_input_tokens": 3, "output_tokens": 1}
    if text: emit({"type": "assistant", "message": {"id": id, "usage": told, "content": [{"type": "text", "text": text}]}})
    for name, given in calls:
        uses += 1
        emit({"type": "assistant", "message": {"id": id, "usage": told, "content": [{"type": "tool_use", "id": "toolu_%d" % uses, "name": "mcp__cell__" + name, "input": given}]}})
    if not early:
        for name, given in calls: send("tools/call", {"name": name, "arguments": given})
    results = [answer() for _ in calls]
    for result in results: emit({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "..."}]}})
    return results
def result(cost):
    emit({"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": cost, "num_turns": 9, "usage": {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20, "output_tokens": 7}})
if model == "fake-script":
    looked = reply("m1", "Looking.", [("look", {"camera": "overhead"}), ("status", {})])
    if [part["type"] for part in looked[0]["result"]["content"]] != ["text", "image"]: fail("a look gave no picture")
    reply("m2", "That will do.", [])
    result(0.01)
    nudge = json.loads(sys.stdin.readline())
    if nudge["message"]["content"][0]["text"] != EXPECT["nudge"]: fail("not told to go on")
    reply("m3", None, [("end_shift", {})])
    reply("m4", "Done.", [])
    result(0.02)
elif model == "fake-busy":
    for turn in range(1, 1000): reply("m%d" % turn, None, [("status", {})], early=True)
sys.stdin.read()
"#;

/// With a simulator: an agent that is the `claude` CLI is started with none of its own tools, settings or hooks from
/// an empty folder, is given the brief and, once, the nudge; its turns, tokens and dollars are read from its stream;
/// a call it sends in a reply past the turn limit does not reach the cell even when the call arrives before the word
/// of the reply does; and a CLI that reports a tool of its own is not given a shift at all. The CLI here is a stand-in.
#[tokio::test]
async fn an_agent_run_through_the_claude_cli_is_held_to_the_cells_tools_and_the_turn_limit() {
    use std::os::unix::fs::PermissionsExt;
    let Some(mut shop) = shop() else { return };
    let (task, dir) = fixture("cli", Some(300));
    std::fs::write(dir.join("fake.py"), FAKE_CLI).unwrap();
    shop.claude = dir.join("fake-claude");
    let expect = json!({"system": factory::SYSTEM, "nudge": factory::NUDGE}).to_string();
    std::fs::write(&shop.claude, format!("#!/bin/sh\nexec '{}' '{}' '{}' \"$@\"\n", shop.python.display(), dir.join("fake.py").display(), expect.replace('\'', "'\\''"))).unwrap();
    std::fs::set_permissions(&shop.claude, std::fs::Permissions::from_mode(0o755)).unwrap();
    let run = async |model: &str, turns: u64| {
        let agent = Agent::parse(&format!("claude:{model}")).unwrap();
        let out = dir.join("runs").join(agent.folder()).join("the-task").join("0");
        (factory::episode(&shop, &agent, &Job { task: &task, seed: 0, salt: "", out: &out }, &Budget { turns, seconds: 120 }).await, out)
    };
    let (record, out) = run("fake-script", 20).await;
    assert!(record["ended"]["how"] == "end_shift" && record["ended"]["nudged"] == true && record["ended"]["runner_ended_shift"] == false && record["turns"] == 4 && record["tool_calls"] == 3, "{record} {}", std::fs::read_to_string(out.join("agent.log")).unwrap_or_default());
    // Tokens are told for each stretch of the conversation and added; dollars are told as a running total.
    assert!(record["tokens"] == json!({"input": 260, "input_read_from_cache": 200, "input_written_to_cache": 40, "output": 14}) && record["usd"] == 0.02 && record["kind"] == "claude" && record["model"] == "fake-script", "{record}");
    assert!(record["tokens_from"].as_str().is_some_and(|from| !from.contains("stopped")) && record["usd_from"].as_str().is_some_and(|from| !from.contains("stopped")), "{record}");
    assert!(record["client"]["version"] == "0.0.0-fake" && record["client"]["tools"].as_array().unwrap().iter().all(|t| t.as_str().unwrap().starts_with("mcp__cell__")), "{}", record["client"]);
    let said = transcript(&out);
    assert_eq!(said.iter().filter(|l| l["who"] == "agent").map(|l| l["tool"].as_str().unwrap()).collect::<Vec<_>>(), ["look", "status", "end_shift"]);
    assert_eq!(said.iter().filter(|l| l["who"] == "model").map(|l| l["text"].as_str().unwrap()).collect::<Vec<_>>(), ["Looking.", "That will do.", "Done."]);
    assert_eq!(said.iter().filter(|l| l["who"] == "runner" && l["text"] == factory::NUDGE).count(), 1);
    assert!(read(&out.join("score.json"))["profit"].is_number());

    // Three turns: the fourth reply's call was sent before the reply was told of, and is not in the cell's account.
    let (record, out) = run("fake-busy", 3).await;
    assert!(record["ended"]["how"] == "turn_limit" && record["ended"]["runner_ended_shift"] == true && record["turns"] == 3 && record["tool_calls"] == 3, "{record} {}", std::fs::read_to_string(out.join("agent.log")).unwrap_or_default());
    // It was stopped before it counted the stretch, so the count is what it told of each of the four replies it began.
    assert!(record["tokens"] == json!({"input": 24, "input_read_from_cache": 8, "input_written_to_cache": 12, "output": 4}) && record["tokens_from"].as_str().unwrap().contains("stopped") && record["usd"].is_null(), "{record}");
    let said = transcript(&out);
    assert_eq!(said.iter().filter(|l| l["who"] == "agent" && l["tool"] == "status" && l["result"]["clock_s"].is_number()).count(), 3, "{said:?}");
    assert!(said.iter().filter(|l| l["who"] == "agent").all(|l| l["result"]["clock_s"].is_number() || l["result"]["refused"] == "the shift is over"), "{said:?}");
    assert_eq!(read(&out.join("score.json"))["tool_calls"], 4, "the three calls and the runner's end of the shift");

    let (record, out) = run("fake-extra", 20).await;
    assert!(record["ended"]["how"] == "error" && record["ended"]["why"].as_str().unwrap().contains("Bash") && record["tool_calls"] == 0, "{record}");
    assert!(read(&out.join("score.json"))["good"] == 0);
    let (record, _) = run("fake-silent", 20).await;
    assert!(record["ended"]["how"] == "error" && record["ended"]["why"].as_str().unwrap().contains("no credentials") && record["turns"] == 0, "{record}");
}

/// A stand-in for the `codex` CLI, in Python. As `codex debug models` it gives a list of models that each say what
/// the CLI's own say: tools through an interpreter, agents, a patch tool, web search, its own instructions. As
/// `codex app-server` it refuses to start unless it was started as an agent must be (its own tools off by name, a
/// list of one model with all of that taken out and the fixed system prompt put in, a home that holds a login and
/// nothing else, an empty folder), and then speaks the app server's protocol: it wants the conversation begun with
/// the system prompt, the cell's tools as its client's and nothing kept, tells the items it would send a model, and
/// sends each call of a tool to its client as a request. The model's name chooses the conversation: `fake-script`
/// looks, asks for the status, sends a look that does not fit, stops, and ends the shift when told to go on;
/// `fake-busy` asks for the status for ever, sending each call before it tells of the reply that asked for it;
/// `fake-extra` tells of tools of its own; `fake-asks` asks its client for leave to run a command; `fake-limit` has
/// its turn fail as an account out of usage does; `fake-silent` ends without a word.
const FAKE_CODEX: &str = r#"
import json, os, sys, time
EXPECT = json.loads(sys.argv[1])
args = sys.argv[2:]
def fail(why):
    sys.stderr.write(why + "\n")
    sys.exit(3)
def entry(slug, priority, visibility="list"):
    return {"slug": slug, "priority": priority, "visibility": visibility, "tool_mode": "code_mode_only", "multi_agent_version": "v2", "multi_agent_reasoning_effort": "xhigh",
            "apply_patch_tool_type": "freeform", "web_search_tool_type": "text_and_image", "shell_type": "unified_exec", "supports_search_tool": True, "experimental_supported_tools": ["clock"],
            "base_instructions": "You are Codex.", "model_messages": {"instructions_template": "You are Codex."}, "default_reasoning_level": "low", "default_verbosity": "low", "context_window": 1000}
if args == ["debug", "models"]:
    print(json.dumps({"models": [entry("fake-hidden", 0, "hide"), entry("fake-busy", 3), entry("fake-script", 1)] + [entry("fake-" + name, 9) for name in ["extra", "asks", "limit", "silent"]]}))
    sys.exit(0)
if args[0] != "app-server": fail("not started as an app server")
sets = [args[i + 1] for i, arg in enumerate(args) if arg == "-c"]
offs = [args[i + 1] for i, arg in enumerate(args) if arg == "--disable"]
if [s for s in EXPECT["set"] if s not in sets] or [o for o in EXPECT["off"] if o not in offs]: fail("something of its own is not switched off")
home = os.environ.get("CODEX_HOME", "")
if os.listdir(home) != ["auth.json"] or os.listdir("."): fail("the home holds more than a login, or the folder is not empty")
models = json.load(open(json.loads([s for s in sets if s.startswith("model_catalog_json=")][0].split("=", 1)[1])))["models"]
if len(models) != 1: fail("the list is not of one model")
mine = models[0]
if any(key in mine for key in ["tool_mode", "multi_agent_version", "multi_agent_reasoning_effort", "apply_patch_tool_type", "web_search_tool_type"]): fail("the model's entry still gives it tools of the CLI's")
if mine["base_instructions"] != EXPECT["system"] or mine["model_messages"] is not None or mine["experimental_supported_tools"] or mine["supports_search_tool"] or mine["shell_type"] != "disabled": fail("the model's entry is not the fixed one")
model = mine["slug"]
if model == "fake-silent": fail("no credentials")
def read():
    line = sys.stdin.readline()
    if not line: sys.exit(0)
    return json.loads(line)
def emit(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()
def asked(method):
    message = read()
    if message.get("method") != method: fail("asked " + str(message.get("method")) + ", not " + method)
    return message
first = asked("initialize")
if first["params"]["capabilities"].get("experimentalApi") is not True: fail("the client did not ask for the whole protocol")
emit({"id": first["id"], "result": {"userAgent": "fake/0.0.0", "codexHome": home}})
asked("initialized")
emit({"id": asked("mcpServerStatus/list")["id"], "result": {"data": [], "nextCursor": None}})
emit({"id": asked("hooks/list")["id"], "result": {"data": [{"cwd": os.getcwd(), "hooks": [], "warnings": [], "errors": []}]}})
start = asked("thread/start")
begun = start["params"]
if begun["baseInstructions"] != EXPECT["system"] or begun["model"] != model or begun["ephemeral"] is not True or begun["experimentalRawEvents"] is not True: fail("the conversation is not begun as it must be")
if begun["approvalPolicy"] != "never" or begun["sandbox"] != "read-only" or os.path.realpath(begun["cwd"]) != os.path.realpath(os.getcwd()): fail("the conversation could ask for leave, or is not in the empty folder")
tools = begun["dynamicTools"]
if len(tools) < 5 or any(tool["type"] != "function" or not tool["description"] or tool["inputSchema"]["type"] != "object" for tool in tools): fail("the cell's tools are not the client's")
emit({"id": start["id"], "result": {"thread": {"id": "t1"}, "model": model, "modelProvider": "fake", "instructionSources": [], "approvalPolicy": "never", "sandbox": {"type": "readOnly"}, "reasoningEffort": None}})
turn = asked("turn/start")
brief = turn["params"]["input"][0]["text"]
if turn["params"]["threadId"] != "t1" or len(brief) < 200: fail("the first turn is not the brief")
emit({"id": turn["id"], "result": {"turn": {"id": "u1"}}})
def raw(item): emit({"method": "rawResponseItem/completed", "params": {"threadId": "t1", "turnId": "u1", "item": item}})
given = [{"type": "namespace", "name": "functions", "description": "", "tools": [{"type": "function", "name": tool["name"]} for tool in tools]}]
if model == "fake-extra":
    given[0]["tools"].append({"type": "custom", "name": "exec"})
    given.append({"type": "namespace", "name": "web", "tools": [{"type": "function", "name": "run"}]})
raw({"type": "additional_tools", "role": "developer", "tools": given})
raw({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": EXPECT["system"]}]})
raw({"type": "message", "role": "user", "content": [{"type": "input_text", "text": brief}]})
calls = 0
def reply(text, call, early=False):
    # One reply of a model: a call and its answer, or words, and then the count of its tokens.
    global calls
    answer = None
    if call:
        calls += 1
        request = {"id": "ask-%d" % calls, "method": "item/tool/call", "params": {"threadId": "t1", "turnId": "u1", "callId": "c%d" % calls, "namespace": None, "tool": call[0], "arguments": call[1]}}
        item = {"type": "function_call", "name": call[0], "arguments": json.dumps(call[1]), "call_id": "c%d" % calls}
        if early:
            emit(request)
            time.sleep(0.2)
            raw(item)
        else:
            raw(item)
            emit({"method": "item/started", "params": {"item": {"type": "dynamicToolCall", "id": "c%d" % calls, "tool": call[0]}}})
            emit(request)
        answer = read()
        if answer.get("id") != request["id"]: fail("a call was not answered under its id")
    if text:
        raw({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]})
        emit({"method": "item/completed", "params": {"item": {"type": "agentMessage", "id": "m", "text": text}}})
    emit({"method": "rawResponse/completed", "params": {"threadId": "t1", "turnId": "u1", "usage": {"inputTokens": 100, "cachedInputTokens": 80, "cacheWriteInputTokens": 0, "outputTokens": 7, "reasoningOutputTokens": 2, "totalTokens": 107}}})
    return answer and answer["result"]
def done(status="completed", error=None): emit({"method": "turn/completed", "params": {"threadId": "t1", "turn": {"id": "u1", "status": status, "error": error, "items": []}}})
if model == "fake-script":
    looked = reply(None, ("look", {"camera": "overhead"}))
    if [part["type"] for part in looked["contentItems"]] != ["inputText", "inputImage"] or not looked["contentItems"][1]["imageUrl"].startswith("data:image/png;base64,iVBOR") or looked["success"] is not True: fail("a look gave no picture")
    if json.loads(looked["contentItems"][0]["text"])["picture"] != "attached": fail("a look named where its picture is kept")
    if reply("Looking.", ("status", {}))["success"] is not True: fail("the status was refused")
    if reply(None, ("look", {"camera": 5}))["success"] is not False: fail("a call that does not fit was not said to have failed")
    reply("That will do.", None)
    done()
    nudge = asked("turn/start")
    if nudge["params"]["input"][0]["text"] != EXPECT["nudge"]: fail("not told to go on")
    emit({"id": nudge["id"], "result": {"turn": {"id": "u2"}}})
    reply(None, ("end_shift", {}))
elif model == "fake-busy":
    for turn in range(1, 1000): reply(None, ("status", {}), early=True)
elif model == "fake-asks":
    emit({"id": 70, "method": "item/commandExecution/requestApproval", "params": {"threadId": "t1", "turnId": "u1", "command": "ls"}})
elif model == "fake-limit":
    emit({"method": "error", "params": {"error": {"message": "You've hit your usage limit.", "codexErrorInfo": "usageLimitExceeded"}, "willRetry": False}})
    done("failed", {"message": "You've hit your usage limit. Try again at 9:41 PM.", "codexErrorInfo": "usageLimitExceeded"})
sys.stdin.read()
"#;

/// With a simulator: an agent that is the `codex` CLI is started with none of its own tools, a model's entry with
/// the CLI's tools and instructions taken out, a home that holds only a login, from an empty folder; the cell's
/// tools are its client's and a look's picture goes back as a picture; it is given the brief and, once, the nudge;
/// its turns and tokens are read from what it tells of each reply; a call in a reply past the turn limit is not
/// answered even when it comes before the word of the reply; and a CLI that tells of a tool of its own, asks its
/// client for anything else, or has its turn fail, is an episode that ended on an error which says so in the CLI's
/// own words. The CLI here is a stand-in.
#[tokio::test]
async fn an_agent_run_through_the_codex_cli_is_held_to_the_cells_tools_and_the_turn_limit() {
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(Agent::parse("codex:gpt-6.2-sol").unwrap().folder(), "codex-gpt-6-2-sol");
    assert!(Agent::parse("codex:").unwrap().spec() == "codex:" && Agent::parse("codex:a model").is_err());
    let Some(mut shop) = shop() else { return };
    let (task, dir) = fixture("codex", Some(300));
    std::fs::write(dir.join("fake.py"), FAKE_CODEX).unwrap();
    shop.codex = dir.join("fake-codex");
    let expect = json!({"system": factory::SYSTEM, "nudge": factory::NUDGE, "set": factory::CODEX_SET, "off": factory::CODEX_OFF}).to_string();
    std::fs::write(&shop.codex, format!("#!/bin/sh\nexec '{}' '{}' '{}' \"$@\"\n", shop.python.display(), dir.join("fake.py").display(), expect.replace('\'', "'\\''"))).unwrap();
    std::fs::set_permissions(&shop.codex, std::fs::Permissions::from_mode(0o755)).unwrap();
    // A home that has a login is used as it is, and one with configuration in it is not used at all.
    shop.codex_home = dir.join("configured");
    std::fs::create_dir_all(&shop.codex_home).unwrap();
    std::fs::write(shop.codex_home.join("config.toml"), "model = \"other\"\n").unwrap();
    assert!(factory::codex_home(&shop).is_err_and(|e| e.to_string().contains("config.toml")));
    shop.codex_home = dir.join("home");
    std::fs::create_dir_all(&shop.codex_home).unwrap();
    std::fs::write(shop.codex_home.join("auth.json"), "{}").unwrap();
    let run = async |model: &str, turns: u64| {
        let agent = Agent::parse(&format!("codex:{model}")).unwrap();
        let out = dir.join("runs").join(agent.folder()).join("the-task").join("0");
        (factory::episode(&shop, &agent, &Job { task: &task, seed: 0, salt: "", out: &out }, &Budget { turns, seconds: 120 }).await, out)
    };
    // With no model named, the first of the models the CLI's list shows: not the hidden one before it.
    let (record, out) = run("", 20).await;
    assert!(record["ended"]["how"] == "end_shift" && record["ended"]["nudged"] == true && record["ended"]["runner_ended_shift"] == false && record["turns"] == 5 && record["tool_calls"] == 4, "{record} {}", std::fs::read_to_string(out.join("agent.log")).unwrap_or_default());
    assert!(record["tokens"] == json!({"input": 500, "input_read_from_cache": 400, "input_written_to_cache": 0, "output": 35}) && record["usd"].is_null() && record["kind"] == "codex" && record["model"] == "fake-script" && record["agent"] == "codex:", "{record}");
    assert!(record["tokens_from"].as_str().is_some_and(|from| !from.contains("stopped")), "{record}");
    let client = &record["client"];
    assert!(client["user_agent"] == "fake/0.0.0" && client["tools"].as_array().unwrap().len() > 5 && client["tools"].as_array().unwrap().iter().any(|t| t == "end_shift") && client["model_entry"]["tool_mode_was"] == "code_mode_only", "{client}");
    assert_eq!(client["messages_besides_the_brief"], json!([{"role": "developer", "text": factory::SYSTEM}]), "what the model was sent besides the brief and the nudge is the system prompt");
    let said = transcript(&out);
    assert_eq!(said.iter().filter(|l| l["who"] == "agent").map(|l| l["tool"].as_str().unwrap()).collect::<Vec<_>>(), ["look", "status", "look", "end_shift"]);
    assert!(said.iter().filter(|l| l["who"] == "agent").nth(2).unwrap()["result"]["refused"].is_string() && said.iter().any(|l| l["picture"] == "pictures/look-001-overhead.png"), "{said:?}");
    assert_eq!(said.iter().filter(|l| l["who"] == "model").map(|l| l["text"].as_str().unwrap()).collect::<Vec<_>>(), ["Looking.", "That will do."]);
    assert_eq!(said.iter().filter(|l| l["who"] == "runner" && l["text"] == factory::NUDGE).count(), 1);
    assert!(read(&out.join("score.json"))["profit"].is_number());
    assert_eq!(std::fs::read_dir(&shop.codex_home).unwrap().count(), 1, "nothing was added to the home");

    // Three turns: the fourth reply's call came before the reply was told of, and is not in the cell's account.
    let (record, out) = run("fake-busy", 3).await;
    assert!(record["ended"]["how"] == "turn_limit" && record["ended"]["runner_ended_shift"] == true && record["turns"] == 3 && record["tool_calls"] == 3, "{record} {}", std::fs::read_to_string(out.join("agent.log")).unwrap_or_default());
    assert!(record["tokens"] == json!({"input": 300, "input_read_from_cache": 240, "input_written_to_cache": 0, "output": 21}) && record["model"] == "fake-busy", "{record}");
    let said = transcript(&out);
    assert_eq!(said.iter().filter(|l| l["who"] == "agent" && l["tool"] == "status" && l["result"]["clock_s"].is_number()).count(), 3, "{said:?}");
    assert_eq!(said.iter().filter(|l| l["who"] == "agent").count(), 3, "{said:?}");
    assert_eq!(read(&out.join("score.json"))["tool_calls"], 4, "the three calls and the runner's end of the shift");

    let (record, out) = run("fake-extra", 20).await;
    assert!(record["ended"]["how"] == "error" && record["ended"]["why"].as_str().unwrap().contains("exec, web.run") && record["tool_calls"] == 0 && record["turns"] == 0, "{record}");
    assert!(read(&out.join("score.json"))["good"] == 0);
    let (record, _) = run("fake-asks", 20).await;
    assert!(record["ended"]["how"] == "error" && record["ended"]["why"].as_str().unwrap().contains("item/commandExecution/requestApproval") && record["tool_calls"] == 0, "{record}");
    let (record, _) = run("fake-limit", 20).await;
    assert!(record["ended"]["how"] == "error" && record["ended"]["why"].as_str().unwrap().contains("usageLimitExceeded") && record["ended"]["why"].as_str().unwrap().contains("You've hit your usage limit. Try again at 9:41 PM."), "{record}");
    let (record, _) = run("fake-silent", 20).await;
    assert!(record["ended"]["how"] == "error" && record["ended"]["why"].as_str().unwrap().contains("no credentials") && record["turns"] == 0, "{record}");
    let (record, _) = run("fake-absent", 20).await;
    assert!(record["ended"]["how"] == "error" && record["ended"]["why"].as_str().unwrap().contains("no model \"fake-absent\"; it has fake-hidden, fake-busy, fake-script"), "{record}");
}

/// A copy of a kept episode, its pictures with it, to be tampered with.
fn copied(from: &Path, to: &Path) -> PathBuf {
    std::fs::create_dir_all(to.join("pictures")).unwrap();
    for name in ["agent.json", "score.json", "transcript.jsonl"] {
        std::fs::copy(from.join(name), to.join(name)).unwrap();
    }
    for picture in std::fs::read_dir(from.join("pictures")).unwrap().flatten() {
        std::fs::copy(picture.path(), to.join("pictures").join(picture.file_name())).unwrap();
    }
    to.to_path_buf()
}

/// Writes a kept transcript again with one of its calls changed: the first call of the tool named.
fn tamper(dir: &Path, tool: &str, change: impl Fn(&mut Value)) {
    let mut lines = transcript(dir);
    change(lines.iter_mut().find(|l| l["tool"] == tool).unwrap());
    std::fs::write(dir.join("transcript.jsonl"), lines.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
}

/// With a simulator: an episode keeps the hashes of the task's file and the simulator's scripts it ran on, and a
/// replay of it on a fresh simulator, with no model anywhere, reproduces the brief, every call's answer, the
/// account and the picture; a baseline's shift is reproduced by its scripted operator working again. A transcript
/// with an answer changed, or a call's arguments, and an account with a number changed are each caught, and the
/// place is said. A picture that is not the kept one is counted and is no divergence. An episode is not replayed on
/// a salt that is not its own, and one that does not say what it ran on, or ran on other scripts, is replayed with a
/// warning. The episode's folder is left as it was.
#[tokio::test]
async fn a_kept_shift_is_reproduced_by_a_replay_and_one_tampered_with_is_caught() {
    use sha2::Digest;
    let Some(shop) = shop() else { return };
    let (task, dir) = fixture("replay", Some(300));
    let (url, _) = chat_server().await;
    let (seed, salt, scripts) = (20_261_208, "s4lt-QRT-71c4", factory::Scripts::own());
    let agent = Agent::Api(Api { url, model: "script".into(), key: String::new(), max_tokens: 1000 });
    let kept = dir.join("runs").join(agent.folder()).join("the-task").join(seed.to_string());
    let record = factory::episode(&shop, &agent, &Job { task: &task, seed, salt, out: &kept }, &Budget { turns: 20, seconds: 300 }).await;
    assert!(record["ended"]["how"] == "end_shift" && record["tool_calls"] == 5, "{record}");
    let ran_on = record["ran_on"].as_object().unwrap();
    assert!(ran_on.len() == 3 && ran_on.values().all(|hash| hash.as_str().is_some_and(|h| h.len() == 64)) && ran_on["task_sha256"] == hex::encode(&sha2::Sha256::digest(std::fs::read(&task).unwrap())[..]), "{record}");
    assert!(ran_on["factory_py_sha256"] == hex::encode(&sha2::Sha256::digest(scripts.factory.as_bytes())[..]) && ran_on["cell_py_sha256"] == hex::encode(&sha2::Sha256::digest(scripts.cell.as_bytes())[..]), "{record}");
    let listing = |dir: &Path| -> Vec<(PathBuf, Vec<u8>)> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().chain(std::fs::read_dir(dir.join("pictures")).unwrap()).flatten().map(|f| f.path()).filter(|p| p.is_file()).collect();
        files.sort();
        files.into_iter().map(|file| (file.clone(), std::fs::read(&file).unwrap())).collect()
    };
    let before = listing(&kept);

    let again = factory::replayed(&shop, &kept, &task, salt, &scripts).await;
    assert!(again["outcome"] == "reproduced" && again["calls"] == 5 && again["calls_that_differ"] == 0 && again["brief_same"] == true && again["account_same"] == true && again["first_call_that_differs"].is_null(), "{again}");
    assert!(again["pictures"] == json!({"same": 1, "differ": 0, "not_kept": 0}) && again["warnings"] == json!([]), "{again}");
    assert!(listing(&kept) == before, "a replay wrote to the episode it replayed");

    // The reference operator's shift, which has no calls in its transcript, comes to the same account when it works again.
    let scripted = dir.join("runs/baseline-reference/the-task/3");
    let worked = factory::episode(&shop, &Agent::parse("baseline:reference").unwrap(), &Job { task: &task, seed: 3, salt, out: &scripted }, &Budget { turns: 1, seconds: 600 }).await;
    assert_eq!(worked["ended"]["how"], "baseline", "{worked}");
    let again = factory::replayed(&shop, &scripted, &task, salt, &scripts).await;
    assert!(again["outcome"] == "reproduced" && again["calls"] == 0 && again["kind"] == "baseline", "{again}");

    // An answer that is not the one the cell gave: caught at that call, and the calls after it and the account still agree.
    let changed = copied(&kept, &dir.join("answer"));
    tamper(&changed, "status", |line| line["result"]["clock_s"] = json!(line["result"]["clock_s"].as_f64().unwrap() + 0.1));
    let again = factory::replayed(&shop, &changed, &task, salt, &scripts).await;
    let first = &again["first_call_that_differs"];
    assert!(again["outcome"] == "diverged" && again["calls_that_differ"] == 1 && again["account_same"] == true && first["call"] == 2 && first["tool"] == "status" && first["differs"].as_str().unwrap().starts_with("clock_s: was "), "{again}");
    // A call that is not the one the agent made: two cycles where it ran one, so that answer and the account are others.
    let changed = copied(&kept, &dir.join("call"));
    tamper(&changed, "run", |line| line["args"] = json!({"cycles": 2}));
    let again = factory::replayed(&shop, &changed, &task, salt, &scripts).await;
    assert!(again["outcome"] == "diverged" && again["first_call_that_differs"]["call"] == 3 && again["first_call_that_differs"]["tool"] == "run" && again["account_same"] == false, "{again}");
    // An account that is not the simulator's, and a picture that is not the camera's: the first is a divergence and the second is counted.
    let changed = copied(&kept, &dir.join("account"));
    let mut account = read(&changed.join("score.json"));
    account["good"] = json!(account["good"].as_u64().unwrap() + 1);
    std::fs::write(changed.join("score.json"), account.to_string()).unwrap();
    let picture = changed.join(transcript(&changed).iter().find_map(|l| l["picture"].as_str()).unwrap());
    std::fs::write(&picture, [&std::fs::read(&picture).unwrap()[..], b"more"].concat()).unwrap();
    let again = factory::replayed(&shop, &changed, &task, salt, &scripts).await;
    assert!(again["outcome"] == "diverged" && again["calls_that_differ"] == 0 && again["account_same"] == false && again["account_differs"].as_str().unwrap().starts_with("good: was "), "{again}");
    assert!(again["pictures"] == json!({"same": 0, "differ": 1, "not_kept": 0}), "{again}");
    std::fs::copy(kept.join("score.json"), changed.join("score.json")).unwrap();
    let again = factory::replayed(&shop, &changed, &task, salt, &scripts).await;
    assert!(again["outcome"] == "reproduced" && again["pictures"]["differ"] == 1, "a picture that differs is no divergence: {again}");

    // Another salt is another shift, and is refused by the hash the episode keeps; the salt is not in what is said.
    let again = factory::replayed(&shop, &kept, &task, "another", &scripts).await;
    assert!(again["outcome"] == "not replayed" && again["why"].as_str().unwrap().contains("salt") && !again.to_string().contains(salt), "{again}");
    // An episode from before the hashes were kept is replayed and said to be one; so is one that ran on another factory.py.
    let old = copied(&kept, &dir.join("runs/old/the-task/1"));
    let mut record = read(&old.join("agent.json"));
    record.as_object_mut().unwrap().remove("ran_on");
    std::fs::write(old.join("agent.json"), record.to_string()).unwrap();
    let other = copied(&kept, &dir.join("runs/other/the-task/1"));
    let mut record = read(&other.join("agent.json"));
    record["ran_on"]["factory_py_sha256"] = json!("0".repeat(64));
    std::fs::write(other.join("agent.json"), record.to_string()).unwrap();
    copied(&dir.join("call"), &dir.join("runs/other/the-task/2"));

    // The whole folder: each episode's outcome, the counts for all and for each agent, and each warning with how many it is of.
    let tasks = vec![("the-task".to_string(), task.clone())];
    let report = factory::replay(&shop, &factory::Replay { runs: &dir.join("runs"), agents: None, names: None, seeds: None, salt, tasks: &tasks, scripts: &scripts, parallel: 2 }).await;
    assert!(report["summary"]["episodes"] == 5 && report["summary"]["reproduced"] == 4 && report["summary"]["diverged"] == 1 && report["summary"]["not_replayed"] == 0 && report["summary"]["pictures"]["same"] == 4, "{}", report["summary"]);
    assert!(report["agents"]["other"]["reproduced"] == 1 && report["agents"]["other"]["diverged"] == 1 && report["agents"]["baseline-reference"]["reproduced"] == 1, "{}", report["agents"]);
    let warnings = report["warnings"].as_array().unwrap();
    assert!(warnings.len() == 2 && warnings.iter().any(|w| w["episodes"] == 1 && w["warning"].as_str().unwrap().contains("keeps no hashes")) && warnings.iter().any(|w| w["episodes"] == 1 && w["warning"].as_str().unwrap().starts_with("factory.py is not the one it ran on")), "{}", report["warnings"]);
    let episodes = report["episodes"].as_array().unwrap();
    assert!(episodes.iter().any(|e| e["agent"] == "other" && e["seed"] == 2 && e["outcome"] == "diverged" && e["first_call_that_differs"]["tool"] == "run") && !report.to_string().contains(salt), "{}", report["episodes"]);
    // Asked for one agent as `-agent` names it, and for a seed nobody ran: that agent's episodes, and none.
    let one = factory::replay(&shop, &factory::Replay { runs: &dir.join("runs"), agents: Some(vec!["baseline:reference".into()]), names: None, seeds: None, salt: "another", tasks: &tasks, scripts: &scripts, parallel: 1 }).await;
    assert!(one["summary"]["episodes"] == 1 && one["summary"]["not_replayed"] == 1, "{}", one["summary"]);
}
