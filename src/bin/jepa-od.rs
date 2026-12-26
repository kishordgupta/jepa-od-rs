//! Command-line interface: fit a detector on a CSV file, score another one,
//! evaluate scores.

use clap::{Args, Parser, Subcommand, ValueEnum};
use jepa_od_rs::metrics::{acf_window, ts_metrics};
use jepa_od_rs::{
    AnyDetector, Detector, JepaConfig, JepaOd, Progress, Score, TJepaConfig, TJepaOd, TsJepaConfig,
    TsJepaOd, Variant,
};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{Map, Value};
use std::error::Error;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Outlier detection with Joint-Embedding Predictive Architectures.
#[derive(Parser)]
#[command(name = "jepa-od", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Fit a detector on the rows of a CSV file and store it
    Fit(Fit),
    /// Score the rows of a CSV file with a stored detector
    Score(ScoreArgs),
    /// Compute the nine TSB-AD measures of a score column
    Evaluate(Evaluate),
    /// List the JEPA versions and their constants
    Variants,
    /// Print the options of a detector as JSON, a start for --config
    Defaults {
        #[arg(value_enum, default_value_t = Kind::Ts)]
        detector: Kind,
    },
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Kind {
    /// Time series: one row per timestamp, one column per channel
    Ts,
    /// Rows of features
    Jepa,
    /// Rows of features, trained with the recipe of T-JEPA
    Tjepa,
}

/// Which columns of a CSV file are the data.
#[derive(Args)]
struct Input {
    /// CSV file, or - for the standard input
    input: PathBuf,
    /// Columns to use, by name or by position from 0; all if not given
    #[arg(long, value_delimiter = ',')]
    columns: Vec<String>,
    /// Columns to leave out, such as a timestamp or a label
    #[arg(long, value_delimiter = ',')]
    drop: Vec<String>,
    /// The file has no line of column names
    #[arg(long)]
    no_header: bool,
}

#[derive(Args)]
struct Fit {
    #[command(flatten)]
    input: Input,
    /// File for the fitted detector
    #[arg(short, long)]
    model: PathBuf,
    /// Kind of detector
    #[arg(short, long, value_enum, default_value_t = Kind::Ts)]
    detector: Kind,
    /// JSON file with options; see `jepa-od defaults`
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// One option, for example --set window_size=60; overrides --config
    #[arg(short, long = "set", value_name = "NAME=VALUE")]
    set: Vec<String>,
    /// Do not report the progress
    #[arg(short, long)]
    quiet: bool,
}

#[derive(Args)]
struct ScoreArgs {
    #[command(flatten)]
    input: Input,
    /// File of the fitted detector
    #[arg(short, long)]
    model: PathBuf,
    /// CSV file for the scores; the standard output if not given
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Another score than the one the detector was fitted with
    #[arg(long)]
    score: Option<Score>,
}

#[derive(Args)]
struct Evaluate {
    /// CSV file with a label and a score column, or - for the standard input
    input: PathBuf,
    /// Column of the labels, 1 for anomalous timestamps
    #[arg(long, default_value = "label")]
    label: String,
    /// Column of the scores
    #[arg(long, default_value = "score")]
    score: String,
    /// Largest label extension of the VUS measures; if not given, the dominant
    /// period of the column --series, or 100
    #[arg(long)]
    window: Option<usize>,
    /// Column of the series, to find its dominant period
    #[arg(long, conflicts_with = "window")]
    series: Option<String>,
}

fn main() -> ExitCode {
    let done = match Cli::parse().command {
        Command::Fit(a) => fit(&a),
        Command::Score(a) => score(&a),
        Command::Evaluate(a) => evaluate(&a),
        Command::Variants => variants(),
        Command::Defaults { detector } => defaults(detector),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        // the reader of a pipe, such as `head`, has seen enough
        Err(e) if is_broken_pipe(&*e) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn is_broken_pipe(e: &(dyn Error + 'static)) -> bool {
    let io = e.downcast_ref::<io::Error>().map(io::Error::kind);
    let csv = e.downcast_ref::<csv::Error>().and_then(|e| match e.kind() {
        csv::ErrorKind::Io(e) => Some(e.kind()),
        _ => None,
    });
    io.or(csv) == Some(io::ErrorKind::BrokenPipe)
}

// ----------------------------------------------------------------------
// CSV files
// ----------------------------------------------------------------------

/// A CSV file as text cells.
struct Table {
    names: Vec<String>,
    rows: Vec<csv::StringRecord>,
}

impl Table {
    fn read(path: &Path, header: bool) -> Result<Self> {
        let source: Box<dyn Read> = if path == Path::new("-") {
            Box::new(io::stdin().lock())
        } else {
            Box::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?)
        };
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(header)
            .trim(csv::Trim::All)
            .from_reader(BufReader::new(source));
        let rows = reader
            .records()
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let names = if header {
            reader.headers()?.iter().map(str::to_string).collect()
        } else {
            (0..rows.first().map_or(0, csv::StringRecord::len))
                .map(|i| i.to_string())
                .collect()
        };
        Ok(Table { names, rows })
    }

    /// Position of a column that is given by its name or its position.
    fn column(&self, name: &str) -> Result<usize> {
        let by_name = self.names.iter().position(|n| n == name);
        let by_position = || name.parse().ok().filter(|i| *i < self.names.len());
        by_name.or_else(by_position).ok_or_else(|| {
            format!(
                "no column {name:?}; the columns are {}",
                self.names.join(", ")
            )
            .into()
        })
    }

    fn value(&self, row: usize, column: usize) -> Result<f64> {
        let cell = &self.rows[row][column];
        cell.parse().map_err(|_| {
            let name = &self.names[column];
            format!(
                "data row {}, column {name:?}: {cell:?} is not a number",
                row + 1
            )
            .into()
        })
    }

    fn values(&self, column: usize) -> Result<Vec<f64>> {
        (0..self.rows.len())
            .map(|r| self.value(r, column))
            .collect()
    }
}

impl Input {
    fn matrix(&self) -> Result<Vec<Vec<f64>>> {
        let t = Table::read(&self.input, !self.no_header)?;
        let mut columns: Vec<usize> = if self.columns.is_empty() {
            (0..t.names.len()).collect()
        } else {
            self.columns
                .iter()
                .map(|c| t.column(c))
                .collect::<Result<_>>()?
        };
        for name in &self.drop {
            let i = t.column(name)?;
            columns.retain(|c| *c != i);
        }
        if columns.is_empty() {
            return Err("no columns are left".into());
        }
        (0..t.rows.len())
            .map(|r| columns.iter().map(|c| t.value(r, *c)).collect())
            .collect()
    }
}

// ----------------------------------------------------------------------
// options
// ----------------------------------------------------------------------

/// The default options, changed by a file and by `NAME=VALUE` pairs.
fn options<C: Default + Serialize + DeserializeOwned>(args: &Fit) -> Result<C> {
    let Value::Object(mut all) = serde_json::to_value(C::default())? else {
        return Err("the options are no JSON object".into());
    };
    if let Some(path) = &args.config {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let given: Map<String, Value> = serde_json::from_reader(BufReader::new(file))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        all.extend(given);
    }
    for pair in &args.set {
        let (name, value) = pair
            .split_once('=')
            .ok_or_else(|| format!("{pair:?} is not NAME=VALUE"))?;
        // a bare word is a string: --set variant=lewm
        let value =
            serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_string()));
        match name.split_once('.') {
            // --set variant_params.cov_weight=40
            Some((outer, inner)) => match all.get_mut(outer) {
                Some(Value::Object(map)) => {
                    map.insert(inner.to_string(), value);
                }
                _ => return Err(format!("{outer:?} has no options of its own").into()),
            },
            None => {
                all.insert(name.to_string(), value);
            }
        }
    }
    serde_json::from_value(Value::Object(all)).map_err(|e| format!("options: {e}").into())
}

// ----------------------------------------------------------------------
// commands
// ----------------------------------------------------------------------

fn fit(args: &Fit) -> Result<()> {
    let x = args.input.matrix()?;
    let report = |p: &Progress| {
        if !args.quiet {
            eprintln!(
                "{} epoch {}/{}: loss {:.5}",
                p.stage, p.epoch, p.epochs, p.loss
            );
        }
    };
    let detector = match args.detector {
        Kind::Ts => {
            let mut d = TsJepaOd::new(options::<TsJepaConfig>(args)?);
            d.fit_with_progress(&x, report)?;
            AnyDetector::TimeSeries(d)
        }
        Kind::Jepa => {
            let mut d = JepaOd::new(options::<JepaConfig>(args)?);
            d.fit_with_progress(&x, report)?;
            AnyDetector::Jepa(d)
        }
        Kind::Tjepa => {
            let mut d = TJepaOd::new(options::<TJepaConfig>(args)?);
            d.fit_with_progress(&x, report)?;
            AnyDetector::TJepa(d)
        }
    };
    detector.save(&args.model)?;
    if !args.quiet {
        let flagged = detector.labels()?.iter().filter(|l| **l == 1).count();
        eprintln!(
            "fitted on {} rows; threshold {:.6}, {flagged} rows above it; stored in {}",
            x.len(),
            detector.threshold()?,
            args.model.display()
        );
    }
    Ok(())
}

fn score(args: &ScoreArgs) -> Result<()> {
    let mut detector =
        AnyDetector::load(&args.model).map_err(|e| format!("{}: {e}", args.model.display()))?;
    if let Some(s) = args.score {
        detector.set_score(s)?;
    }
    let scores = detector.decision_function(&args.input.matrix()?)?;
    let threshold = detector.threshold()?;
    let sink: Box<dyn Write> = match &args.output {
        Some(path) => Box::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?),
        None => Box::new(io::stdout().lock()),
    };
    let mut out = BufWriter::new(sink);
    writeln!(out, "row,score,outlier")?;
    for (i, s) in scores.iter().enumerate() {
        writeln!(out, "{i},{s},{}", u8::from(*s > threshold))?;
    }
    out.flush()?;
    Ok(())
}

fn evaluate(args: &Evaluate) -> Result<()> {
    let t = Table::read(&args.input, true)?;
    let column = t.column(&args.label)?;
    let labels = t
        .values(column)?
        .into_iter()
        .map(|v| {
            if v == 0.0 {
                Ok(0)
            } else if v == 1.0 {
                Ok(1)
            } else {
                Err(format!("label {v} is not 0 or 1"))
            }
        })
        .collect::<std::result::Result<Vec<u8>, _>>()?;
    let scores = t.values(t.column(&args.score)?)?;
    let window = match (&args.window, &args.series) {
        (Some(w), _) => *w,
        (None, Some(name)) => acf_window(&t.values(t.column(name)?)?),
        (None, None) => 100,
    };
    let mut out = io::stdout().lock();
    writeln!(out, "measure,value")?;
    for (metric, value) in ts_metrics(&labels, &scores, window)? {
        writeln!(out, "{metric},{value:.6}")?;
    }
    Ok(())
}

fn variants() -> Result<()> {
    let mut out = io::stdout().lock();
    let width = Variant::ALL.iter().map(|(n, _)| n.len()).max().unwrap_or(0);
    for (name, v) in Variant::ALL {
        let kind = if v.is_stable() {
            "stable"
        } else {
            "experimental"
        };
        let params: Vec<String> = v
            .default_params()
            .iter()
            .map(|(k, p)| format!("{k}={p}"))
            .collect();
        writeln!(out, "{name:<width$} {kind:<13} {}", params.join(" "))?;
    }
    Ok(())
}

fn defaults(detector: Kind) -> Result<()> {
    let json = match detector {
        Kind::Ts => serde_json::to_string_pretty(&TsJepaConfig::default())?,
        Kind::Jepa => serde_json::to_string_pretty(&JepaConfig::default())?,
        Kind::Tjepa => serde_json::to_string_pretty(&TJepaConfig::default())?,
    };
    writeln!(io::stdout().lock(), "{json}")?;
    Ok(())
}
