import { useState } from "react";
import {
  ArrowDown,
  ArrowRight,
  CalendarDays,
  CalendarHeart,
  Check,
  CheckCircle2,
  Clipboard,
  Gem,
  Menu,
  Moon,
  Sparkles,
  X,
} from "lucide-react";
import IntroAnimation from "@/components/ui/scroll-morph-hero";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

const results = [
  { model: "LightGBM + Indian calendar", wape: "18.8%", mae: "58.3", highlight: true },
  { model: "Same model, Gregorian calendar only", wape: "22.5%", mae: "69.6" },
  { model: "Festival-aligned naive", wape: "26.7%", mae: "82.6" },
  { model: "Moving average 28d", wape: "30.7%", mae: "95.0" },
  { model: "Seasonal naive (t-364)", wape: "33.3%", mae: "103.1" },
];

const chartCards = [
  {
    src: "/figures/02_festival_forecasts_test.png",
    alt: "Test-period forecast examples around major Indian festivals",
    caption: "The calendar-aware model follows festival demand peaks more closely.",
    className: "object-contain",
  },
  {
    src: "/figures/03_wape_by_period.png",
    alt: "Forecast WAPE by period for India calendar, Gregorian and seasonal naive models",
    caption: "The Indian calendar helps most when festival dates shift year to year.",
    className: "object-contain",
  },
];

const calendarFeatures = [
  {
    icon: Moon,
    title: "Astronomy, not a date list",
    text: "Tithi, paksha, Adhik maas and Sun position are computed from astronomy with PyEphem.",
  },
  {
    icon: CalendarHeart,
    title: "A wedding-season signal",
    text: "The proxy closes during Chaturmas, Kharmas and Adhik maas, when auspicious wedding dates pause.",
  },
  {
    icon: Gem,
    title: "Festival-aligned memory",
    text: "Compare 3 days before Diwali-2025 with 3 days before Diwali-2024—not a fixed 364-day lag.",
  },
];

const leakageChecks = [
  "All sales-derived features are lagged at least 28 days.",
  "Chronological train, validation and test splits include a 28-day embargo.",
  "The held-out test set is scored once, after model selection.",
  "Leakage tests overwrite future sales and verify earlier features stay unchanged.",
  "No target encoding or global scaling is used.",
];

const commands = [
  "pip install -r requirements.txt",
  "python scripts/train.py",
  "python scripts/forecast.py",
  "streamlit run app/dashboard.py",
].join("\n");

function SectionHeading({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string;
  title: string;
  description: string;
}) {
  return (
    <div className="mx-auto mb-12 max-w-2xl text-center">
      <p className="mb-3 text-xs font-bold uppercase tracking-[0.22em] text-[#d9480f]">
        {eyebrow}
      </p>
      <h2 className="text-3xl font-semibold tracking-tight text-[#1b1b3a] sm:text-4xl">
        {title}
      </h2>
      <p className="mt-4 text-base leading-7 text-slate-600">{description}</p>
    </div>
  );
}

function FigureCard({
  src,
  alt,
  caption,
  imageClassName = "",
}: {
  src: string;
  alt: string;
  caption: string;
  imageClassName?: string;
}) {
  return (
    <figure className="overflow-hidden rounded-2xl border border-slate-200 bg-white p-3 shadow-sm">
      <div className="flex min-h-48 items-center justify-center overflow-hidden rounded-xl bg-slate-50 sm:min-h-64">
        <img
          src={src}
          alt={alt}
          loading="lazy"
          className={`h-full max-h-[22rem] w-full ${imageClassName}`}
        />
      </div>
      <figcaption className="px-2 pb-2 pt-4 text-sm leading-6 text-slate-600">
        {caption}
      </figcaption>
    </figure>
  );
}

export default function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");

  async function copyCommands() {
    try {
      await navigator.clipboard.writeText(commands);
      setCopyState("copied");
    } catch {
      setCopyState("failed");
    }
  }

  const closeMenu = () => setMenuOpen(false);

  return (
    <div className="min-h-screen overflow-x-clip">
      <header className="sticky top-0 z-50 border-b border-slate-200/80 bg-white/90 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <a href="#top" className="flex items-center gap-2.5 font-semibold tracking-tight text-[#1b1b3a]">
            <span className="flex size-9 items-center justify-center rounded-xl bg-orange-50 text-[#d9480f]">
              <CalendarDays size={19} aria-hidden="true" />
            </span>
            <span>India Demand Forecast</span>
          </a>
          <nav aria-label="Main navigation" className="hidden items-center gap-7 md:flex">
            <a className="text-sm text-slate-600 transition hover:text-[#d9480f]" href="#results">Results</a>
            <a className="text-sm text-slate-600 transition hover:text-[#d9480f]" href="#calendar">Calendar</a>
            <a className="text-sm text-slate-600 transition hover:text-[#d9480f]" href="#no-leakage">No leakage</a>
            <a className="text-sm text-slate-600 transition hover:text-[#d9480f]" href="#run-it">Run it</a>
          </nav>
          <Button asChild size="sm" className="hidden bg-[#d9480f] text-white hover:bg-[#b9380b] md:inline-flex">
            <a href="#results">
              Explore results <ArrowRight size={15} aria-hidden="true" />
            </a>
          </Button>
          <button
            type="button"
            className="inline-flex size-10 items-center justify-center rounded-lg border border-slate-200 text-[#1b1b3a] md:hidden"
            aria-label={menuOpen ? "Close navigation" : "Open navigation"}
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((open) => !open)}
          >
            {menuOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
        {menuOpen && (
          <nav aria-label="Mobile navigation" className="grid gap-1 border-t border-slate-100 bg-white px-4 py-3 md:hidden">
            {[
              ["Results", "#results"],
              ["Calendar", "#calendar"],
              ["No leakage", "#no-leakage"],
              ["Run it", "#run-it"],
            ].map(([label, href]) => (
              <a
                key={href}
                href={href}
                onClick={closeMenu}
                className="rounded-lg px-3 py-2.5 text-sm font-medium text-slate-700 hover:bg-orange-50 hover:text-[#d9480f]"
              >
                {label}
              </a>
            ))}
          </nav>
        )}
      </header>

      <main id="top">
        <section aria-label="Introduction" className="relative h-screen w-full">
          <IntroAnimation />
          <a
            href="#results"
            className="absolute bottom-5 left-1/2 z-20 flex -translate-x-1/2 items-center gap-2 rounded-full border border-orange-100 bg-white/90 px-4 py-2 text-xs font-semibold text-[#9a3412] shadow-sm backdrop-blur transition hover:bg-white"
          >
            Explore the results <ArrowDown size={14} aria-hidden="true" />
          </a>
        </section>

        <section id="results" className="scroll-mt-20 bg-[#fffdf9] px-4 py-20 sm:px-6 sm:py-28 lg:px-8">
          <div className="mx-auto max-w-7xl">
            <SectionHeading
              eyebrow="Held-out test · Jul 2025 – Nov 2026"
              title="A calendar signal that moves the needle"
              description="Weighted absolute percentage error (WAPE), lower is better. The model sees festival timing as it shifts across years."
            />

            <div className="grid items-start gap-6 lg:grid-cols-[1.55fr_1fr]">
              <Card className="overflow-hidden rounded-2xl border-slate-200 shadow-sm">
                <CardHeader className="border-b border-slate-100 bg-white px-5 py-5 sm:px-6">
                  <CardTitle className="text-[#1b1b3a]">Held-out model comparison</CardTitle>
                  <CardDescription>Daily demand across 10 cities and 8 categories</CardDescription>
                </CardHeader>
                <CardContent className="p-0">
                  <Table className="min-w-[34rem]">
                    <TableHeader>
                      <TableRow className="bg-slate-50/80 hover:bg-slate-50/80">
                        <TableHead className="pl-5 sm:pl-6">Model</TableHead>
                        <TableHead className="text-right">WAPE ↓</TableHead>
                        <TableHead className="pr-5 text-right sm:pr-6">MAE</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {results.map((result) => (
                        <TableRow
                          key={result.model}
                          className={result.highlight ? "bg-orange-50/80 font-semibold hover:bg-orange-50" : "bg-white"}
                        >
                          <TableCell className={`pl-5 sm:pl-6 ${result.highlight ? "text-[#9a3412]" : "text-slate-700"}`}>
                            {result.model}
                            {result.highlight && (
                              <Badge className="ml-2 border-orange-200 bg-white text-[10px] text-[#b9380b]">
                                BEST
                              </Badge>
                            )}
                          </TableCell>
                          <TableCell className={`text-right tabular-nums ${result.highlight ? "text-[#d9480f]" : "text-slate-700"}`}>
                            {result.wape}
                          </TableCell>
                          <TableCell className="pr-5 text-right tabular-nums text-slate-600 sm:pr-6">
                            {result.mae}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </CardContent>
              </Card>

              <div className="grid gap-4 sm:grid-cols-3 lg:grid-cols-1">
                <Card className="rounded-2xl border-orange-100 bg-white shadow-sm">
                  <CardContent className="flex items-center justify-between gap-4 p-5">
                    <div>
                      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Dhanteras error</p>
                      <p className="mt-2 text-lg font-semibold text-[#1b1b3a]">19.6% <span className="text-slate-400">vs</span> 36.2%</p>
                    </div>
                    <span className="rounded-xl bg-orange-50 px-3 py-2 text-xs font-bold text-[#d9480f]">−46%</span>
                  </CardContent>
                </Card>
                <Card className="rounded-2xl border-orange-100 bg-white shadow-sm">
                  <CardContent className="flex items-center justify-between gap-4 p-5">
                    <div>
                      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Diwali window</p>
                      <p className="mt-2 text-lg font-semibold text-[#1b1b3a]">19.3% <span className="text-slate-400">vs</span> 27.7%</p>
                    </div>
                    <span className="rounded-xl bg-orange-50 px-3 py-2 text-xs font-bold text-[#d9480f]">−30%</span>
                  </CardContent>
                </Card>
                <Card className="rounded-2xl border-orange-100 bg-white shadow-sm">
                  <CardContent className="p-5">
                    <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Walk-forward validation</p>
                    <p className="mt-2 text-lg font-semibold text-[#1b1b3a]">4 folds <span className="text-slate-400">·</span> wins 4/4</p>
                    <p className="mt-1 text-xs text-slate-500">India calendar vs Gregorian features</p>
                  </CardContent>
                </Card>
              </div>
            </div>

            <div className="mt-8 grid gap-5 md:grid-cols-2">
              {chartCards.map((chart) => (
                <FigureCard
                  key={chart.src}
                  src={chart.src}
                  alt={chart.alt}
                  caption={chart.caption}
                  imageClassName={chart.className}
                />
              ))}
            </div>
          </div>
        </section>

        <section id="calendar" className="scroll-mt-20 bg-white px-4 py-20 sm:px-6 sm:py-28 lg:px-8">
          <div className="mx-auto max-w-7xl">
            <SectionHeading
              eyebrow="Calendar intelligence"
              title="Why a month column is not enough"
              description="Indian festivals follow lunar and solar calendars. Their dates—and the demand they create—shift every year."
            />
            <div className="grid items-stretch gap-6 lg:grid-cols-[1.1fr_0.9fr]">
              <FigureCard
                src="/figures/01_festival_date_drift.png"
                alt="Festival dates drifting across Gregorian calendar years"
                caption="A festival's Gregorian date can move substantially from year to year."
                imageClassName="object-contain"
              />
              <div className="grid gap-4 sm:grid-cols-3 lg:grid-cols-1">
                {calendarFeatures.map(({ icon: Icon, title, text }) => (
                  <Card key={title} className="rounded-2xl border-slate-200 shadow-sm">
                    <CardContent className="flex gap-4 p-5 sm:p-6">
                      <span className="flex size-11 shrink-0 items-center justify-center rounded-xl bg-orange-50 text-[#d9480f]">
                        <Icon size={21} strokeWidth={1.8} aria-hidden="true" />
                      </span>
                      <div>
                        <h3 className="font-semibold text-[#1b1b3a]">{title}</h3>
                        <p className="mt-2 text-sm leading-6 text-slate-600">{text}</p>
                      </div>
                    </CardContent>
                  </Card>
                ))}
              </div>
            </div>
            <div className="mt-6">
              <FigureCard
                src="/figures/05_wedding_season_demand.png"
                alt="Retail demand patterns during Indian wedding season"
                caption="Wedding-season demand is represented with a proxy based on Chaturmas, Kharmas and Adhik-maas."
                imageClassName="object-contain"
              />
            </div>
          </div>
        </section>

        <section id="no-leakage" className="scroll-mt-20 bg-[#f7f6f2] px-4 py-20 sm:px-6 sm:py-28 lg:px-8">
          <div className="mx-auto max-w-4xl">
            <SectionHeading
              eyebrow="Evaluation you can trust"
              title="No peeking into the future"
              description="A direct 28-day forecast needs features and validation that respect the point in time a forecast is made."
            />
            <Card className="rounded-3xl border-slate-200 bg-white p-5 shadow-sm sm:p-8">
              <CardContent className="p-0">
                <ul className="space-y-5">
                  {leakageChecks.map((check) => (
                    <li key={check} className="flex items-start gap-3.5">
                      <CheckCircle2 className="mt-0.5 size-5 shrink-0 text-emerald-600" aria-hidden="true" />
                      <span className="text-sm leading-6 text-slate-700 sm:text-base">{check}</span>
                    </li>
                  ))}
                </ul>
                <div className="mt-8 flex flex-wrap items-center gap-3 border-t border-slate-100 pt-6">
                  <Badge variant="secondary" className="gap-1.5 bg-emerald-50 px-3 py-1 text-emerald-800 hover:bg-emerald-50">
                    <Check size={13} aria-hidden="true" /> 24 tests passing
                  </Badge>
                  <span className="text-sm text-slate-500">Leakage, calendar, forecast horizon and split checks.</span>
                </div>
              </CardContent>
            </Card>
          </div>
        </section>

        <section aria-labelledby="data-note-title" className="bg-white px-4 py-16 sm:px-6 lg:px-8">
          <div className="mx-auto max-w-5xl">
            <div className="flex gap-4 rounded-2xl border border-amber-300 bg-amber-50 p-5 sm:p-6">
              <span className="flex size-10 shrink-0 items-center justify-center rounded-full bg-amber-100 text-amber-800">
                <Sparkles size={20} aria-hidden="true" />
              </span>
              <div>
                <h2 id="data-note-title" className="font-semibold text-amber-950">A note about the data</h2>
                <p className="mt-1 text-sm leading-6 text-amber-900 sm:text-base">
                  The demo dataset is synthetic. Results show the pipeline and the value of calendar features,
                  not accuracy on your real business.
                </p>
              </div>
            </div>
          </div>
        </section>

        <section id="run-it" className="scroll-mt-20 bg-[#fffdf9] px-4 py-20 sm:px-6 sm:py-28 lg:px-8">
          <div className="mx-auto max-w-5xl">
            <SectionHeading
              eyebrow="Try it yourself"
              title="Run the forecast locally"
              description="Set up the project, train the model, generate a 28-day forecast and open the dashboard."
            />
            <div className="overflow-hidden rounded-2xl border border-indigo-900/50 bg-[#17172f] shadow-xl">
              <div className="flex items-center justify-between border-b border-white/10 px-4 py-3 sm:px-6">
                <div className="flex items-center gap-2">
                  <span className="size-2.5 rounded-full bg-[#f06565]" />
                  <span className="size-2.5 rounded-full bg-[#fcc419]" />
                  <span className="size-2.5 rounded-full bg-[#69db7c]" />
                  <span className="ml-2 text-xs font-medium text-indigo-200">PowerShell · project root</span>
                </div>
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  onClick={copyCommands}
                  className="text-indigo-100 hover:bg-white/10 hover:text-white"
                >
                  {copyState === "copied" ? <Check size={15} /> : <Clipboard size={15} />}
                  {copyState === "copied" ? "Copied" : "Copy"}
                </Button>
              </div>
              <pre className="overflow-x-auto px-5 py-6 text-sm leading-8 text-slate-100 sm:px-8 sm:py-8"><code>{commands}</code></pre>
              {copyState === "failed" && (
                <p role="status" className="px-5 pb-5 text-sm text-amber-300 sm:px-8">
                  Clipboard access was unavailable. Select and copy the commands above.
                </p>
              )}
              {copyState === "copied" && <span role="status" className="sr-only">Commands copied to clipboard.</span>}
            </div>
            <p className="mt-4 text-center text-xs text-slate-500">
              Python 3.10+ · Windows PowerShell, macOS or Linux
            </p>
          </div>
        </section>
      </main>

      <footer className="bg-[#1b1b3a] px-4 py-8 text-white sm:px-6 lg:px-8">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-3 text-center sm:flex-row sm:text-left">
          <a href="#top" className="flex items-center gap-2 font-semibold">
            <CalendarDays size={18} className="text-[#f59f00]" aria-hidden="true" />
            Indian Sales Demand Forecasting
          </a>
          <p className="text-sm text-indigo-200">Built by Kritika Agrahari</p>
          <a href="#top" className="text-sm text-indigo-200 transition hover:text-white">Back to top ↑</a>
        </div>
      </footer>
    </div>
  );
}
