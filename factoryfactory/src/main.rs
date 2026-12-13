//! The `factory` command: run shifts, report over them, replay kept ones, and the bridge an MCP client starts.

use anyhow::{Context, Result, anyhow, bail};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use factoryfactory::factory;

const USAGE: &str = "usage: factory <command> [flags]

  run -task NAME[,NAME...]|all|FILE.json -seeds 0-4 -agent SPEC -out DIR [-sim DIR] [-salt S] [-parallel 1] [-turns 200] [-minutes 60] [-tasks DIR] [-robots DIR] [-again]
        run episodes of FactoryFactory: an agent operates a simulated assembly cell for a shift through the cell's
        tools, and the simulator, which draws faults the agent cannot see, keeps the shift's true account. A task is
        a JSON file in -tasks (default `catalogue/factory`), named by its \"name\". SPEC is baseline:noop,
        baseline:random, baseline:stock, baseline:reference or baseline:oracle (operators scripted inside the
        simulator); claude:MODEL (the `claude` CLI, or the one named in ERRATA_CLAUDE, run headless with none of its
        own tools, system prompt, settings, hooks or memory, and the cell's tools over MCP); codex:[MODEL] (the
        `codex` CLI, or the one named in ERRATA_CODEX, run as `codex app-server` with the cell's tools given as its
        client's and none of its own: no shell, patch, web, plan, agents, skills, plugins or MCP servers, this
        program's system prompt in place of its own, and for its home the folder ERRATA_CODEX_HOME (default
        `errata-codex-home` under TMPDIR), which holds a link to the login in ~/.codex and none of the user's
        configuration; with no MODEL, the first model of the CLI's own list); or api:[MODEL] (this program's own
        loop against a server that takes OpenAI's chat completions requests: ERRATA_MODEL_URL is its base address,
        ERRATA_MODEL_NAME the model's name there, ERRATA_MODEL_KEY its key if it wants one). Every agent is held to
        -turns replies of the model and -minutes on the wall for an episode; one that stops calling tools is told
        once to go on, and after a second stop the runner ends the shift. DIR/AGENT/TASK/SEED gets transcript.jsonl
        (every call and what came of it), pictures/, score.json (the account, which no agent is shown) and
        agent.json (the agent, its limits, turns, tokens and dollars if known, and how the episode ended). An
        episode already there is left unless -again. -salt (or ERRATA_FACTORY_SALT) goes into the hidden draws with
        the seed. -sim (or ERRATA_SIM) is a folder whose .venv has mujoco, and MUJOCO_GL must name a way to draw
        without a screen (egl). -robots (default `robots`) is the folder `robots/fetch.sh` fills
  report -runs DIR [-out FILE] [-field score] [-seed 0] [-resamples 10000] [-errors zero|out]
        one JSON document from every score.json under DIR: for each agent and task the mean over seeds with a 95%
        interval, for each agent the mean over tasks of those means with an interval from a bootstrap that resamples
        tasks and seeds within them, the paired difference between each two agents on the episodes both ran, and how
        episodes ended. -field is what is averaged (score, or profit where an account has no score). An episode that
        ended on an error is listed, and counts as zero unless -errors out
  replay -runs DIR [-agent A[,A...]] [-task T[,T...]] [-seeds 0-4] [-salt S] [-sim DIR] [-parallel 1] [-out FILE] [-tasks DIR] [-robots DIR] [-scripts DIR]
        check kept episodes against a fresh simulator, with no model: for each episode under DIR (all of them, or
        those of the agents, by folder or as -agent names them, tasks and seeds named) a simulator is started as
        `run` starts one on the same task, seed and salt, the transcript's calls are made again in order (a
        baseline's scripted operator is set to work again), and the account is asked for. Each answer is compared
        with the transcript's and the account with score.json, as JSON; pictures are compared apart, by the SHA-256
        of their bytes, and one that differs is counted and is no divergence. One line an episode says reproduced,
        or the first call that differs and how; then the counts. -out gets all of it as JSON. The exit status is 1
        unless every episode was reproduced. -salt (or ERRATA_FACTORY_SALT) must be the runs' own: an episode keeps
        only a hash of its salt and is not replayed on another. An episode keeps the hashes of the task's file,
        factory.py and cell.py it ran on, and a replay on others, or of an episode from before they were kept, says
        so. -scripts is a folder with the factory.py and cell.py to replay on in place of this program's own. DIR
        is only read
  mcp -socket PATH
        what an MCP client starts to reach a running episode: standard input and output joined to the episode's
        socket, with the token in ERRATA_FACTORY_TOKEN. `run` writes the client's configuration itself

environment: ERRATA_CATALOGUE (the folder of cells, kits, parts and tasks; `catalogue`), ERRATA_SIM, ERRATA_FACTORY_SALT,
  ERRATA_CLAUDE, ERRATA_CODEX, ERRATA_CODEX_HOME, ERRATA_MODEL_URL, ERRATA_MODEL_NAME, ERRATA_MODEL_KEY, ERRATA_MODEL_MAX_TOKENS
";

/// Flags are "-name value"; a flag with no value after it is a switch.
struct Flags(HashMap<String, String>);

impl Flags {
    fn parse(args: &[String]) -> Flags {
        let mut m = HashMap::new();
        let mut i = 0;
        while i < args.len() {
            let name = args[i].trim_start_matches('-').to_string();
            match args.get(i + 1) {
                Some(v) if !v.starts_with('-') => {
                    m.insert(name, v.clone());
                    i += 2;
                }
                _ => {
                    m.insert(name, "true".into());
                    i += 1;
                }
            }
        }
        Flags(m)
    }
    /// Refuses a flag the command does not have, so that a misspelt limit is not quietly replaced by its default.
    fn only(&self, known: &[&str]) -> Result<()> {
        match self.0.keys().find(|k| !known.contains(&k.as_str())) {
            Some(k) => bail!("-{k} is not a flag of this command; it has {}", known.iter().map(|k| format!("-{k}")).collect::<Vec<_>>().join(" ")),
            None => Ok(()),
        }
    }
    fn get(&self, name: &str) -> &str {
        self.0.get(name).map_or("", String::as_str)
    }
    fn need(&self, name: &str) -> Result<&str> {
        self.0.get(name).map(String::as_str).ok_or_else(|| anyhow!("-{name} is required"))
    }
    fn num<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T> {
        match self.0.get(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| anyhow!("-{name} {v:?} is not a number")),
        }
    }
}

fn catalogue() -> PathBuf {
    PathBuf::from(std::env::var("ERRATA_CATALOGUE").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| "catalogue".into()))
}

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        eprintln!("{e:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(what) = args.first() else {
        eprint!("{USAGE}");
        std::process::exit(2);
    };
    let f = Flags::parse(&args[1..]);
    let or = |name: &str, default: &str| if f.get(name).is_empty() { default.to_string() } else { f.get(name).to_string() };
    // Where a simulator and what it needs are found, for the commands that start one.
    let shop = || -> Result<factory::Shop> {
        let sim = Some(f.get("sim").to_string()).filter(|s| !s.is_empty()).or_else(|| std::env::var("ERRATA_SIM").ok().filter(|s| !s.is_empty())).context("-sim or ERRATA_SIM must name a folder whose .venv has mujoco")?;
        Ok(factory::Shop { python: Path::new(&sim).join(".venv/bin/python"), catalogue: catalogue(), robots: or("robots", "robots").into(), bridge: std::env::current_exe()?, claude: std::env::var("ERRATA_CLAUDE").ok().filter(|c| !c.trim().is_empty()).unwrap_or_else(|| "claude".into()).into(),
            codex: std::env::var("ERRATA_CODEX").ok().filter(|c| !c.trim().is_empty()).unwrap_or_else(|| "codex".into()).into(),
            codex_home: std::env::var_os("ERRATA_CODEX_HOME").filter(|h| !h.is_empty()).map_or_else(|| std::env::temp_dir().join("errata-codex-home"), Into::into) })
    };
    let salt = if f.get("salt").is_empty() { std::env::var("ERRATA_FACTORY_SALT").unwrap_or_default() } else { f.get("salt").to_string() };
    let folder: PathBuf = if f.get("tasks").is_empty() { catalogue().join("factory") } else { f.get("tasks").into() };
    match what.as_str() {
        "mcp" => {
            f.only(&["socket"])?;
            let token = std::env::var("ERRATA_FACTORY_TOKEN").context("factory mcp is started by an MCP client that `factory run` configured, with the episode's token in ERRATA_FACTORY_TOKEN")?;
            factory::bridge(Path::new(f.need("socket")?), &token).await?;
            // A read of standard input that will never return would otherwise keep the process from ending.
            std::process::exit(0);
        }
        "run" => {
            f.only(&["task", "seeds", "agent", "out", "sim", "salt", "parallel", "turns", "minutes", "tasks", "robots", "again"])?;
            let agent = factory::Agent::parse(f.need("agent")?)?;
            let shop = shop()?;
            let (tasks, seeds) = (factory::tasks(&folder, f.need("task")?)?, factory::seeds(f.need("seeds")?)?);
            let minutes: f64 = f.num("minutes", 60.0)?;
            if !(minutes.is_finite() && minutes > 0.0) {
                bail!("-minutes {minutes} is not a time above 0");
            }
            let out = PathBuf::from(f.need("out")?);
            let round = factory::Round { tasks: &tasks, seeds: &seeds, salt: &salt, out: &out, budget: factory::Budget { turns: f.num("turns", 200)?, seconds: (minutes * 60.0).ceil() as u64 }, parallel: f.num("parallel", 1)?, again: f.get("again") == "true" };
            let ran = factory::run(&shop, &agent, &round).await?;
            eprintln!("{ran} episode{} run; they are in {}", if ran == 1 { "" } else { "s" }, out.join(agent.folder()).display());
        }
        "replay" => {
            f.only(&["runs", "agent", "task", "seeds", "salt", "sim", "parallel", "out", "tasks", "robots", "scripts"])?;
            let (shop, runs) = (shop()?, PathBuf::from(f.need("runs")?));
            if !runs.is_dir() {
                bail!("-runs {} is not a folder", runs.display());
            }
            let scripts = if f.get("scripts").is_empty() { factory::Scripts::own() } else { factory::Scripts::of(Path::new(f.get("scripts")))? };
            let listed = |name: &str| Some(f.get(name)).filter(|given| !given.is_empty() && *given != "all").map(|given| given.split(',').map(str::to_string).collect::<Vec<_>>());
            let seeds = if f.get("seeds").is_empty() { None } else { Some(factory::seeds(f.get("seeds"))?) };
            let tasks = factory::tasks(&folder, "all")?;
            let asked = factory::Replay { runs: &runs, agents: listed("agent"), names: listed("task"), seeds, salt: &salt, tasks: &tasks, scripts: &scripts, parallel: f.num("parallel", 1)? };
            let report = factory::replay(&shop, &asked).await;
            if !f.get("out").is_empty() {
                std::fs::write(f.get("out"), serde_json::to_string_pretty(&report)? + "\n").with_context(|| format!("writing {}", f.get("out")))?;
            }
            if report["summary"]["reproduced"] != report["summary"]["episodes"] {
                std::process::exit(1);
            }
        }
        "report" => {
            f.only(&["runs", "out", "field", "seed", "resamples", "errors"])?;
            let errors_zero = match f.get("errors") {
                "" | "zero" => true,
                "out" => false,
                other => bail!("-errors must be zero or out, not {other:?}"),
            };
            let field = or("field", "score");
            let asked = factory::Asked { field: &field, seed: f.num("seed", 0)?, resamples: f.num("resamples", 10_000)?, errors_zero };
            let report = serde_json::to_string_pretty(&factory::report(Path::new(f.need("runs")?), &asked))?;
            match f.get("out") {
                "" => println!("{report}"),
                file => std::fs::write(file, report + "\n").with_context(|| format!("writing {file}"))?,
            }
        }
        _ => {
            eprint!("{USAGE}");
            std::process::exit(2);
        }
    }
    Ok(())
}
