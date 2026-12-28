"use client";
import { Activity, Bell, ChartColumn, Code, Cpu, CloudSun, Moon, Sun } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState, type ReactNode } from "react";
import { DataProvider } from "@/lib/data";

const PAGES = [
  { href: "/", label: "Forecast", Icon: CloudSun },
  { href: "/alerts", label: "Alerts", Icon: Bell },
  { href: "/models", label: "Models", Icon: Cpu },
  { href: "/insights", label: "Insights", Icon: ChartColumn },
  { href: "/monitoring", label: "Monitoring", Icon: Activity },
];
const REPO = "https://github.com/Muhammad-Umar26/AgentWeather-Karachi";

function ThemeToggle() {
  const [dark, setDark] = useState(false);
  useEffect(() => setDark(document.documentElement.dataset.theme === "dark"), []);
  const toggle = () => {
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
    setDark(!dark);
  };
  return (
    <button type="button" onClick={toggle} aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
      className="grid size-11 place-items-center rounded-xl border border-line text-muted transition-colors hover:text-fg">
      {dark ? <Sun className="size-5" aria-hidden /> : <Moon className="size-5" aria-hidden />}
    </button>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const item = (href: string) => (path === href ? "text-primary" : "text-muted hover:text-fg");
  return (
    <DataProvider>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:rounded-lg focus:bg-card focus:px-3 focus:py-2">
        Skip to content
      </a>
      <header className="sticky top-0 z-30 border-b border-line bg-bg/85 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center gap-4 px-4">
          <Link href="/" className="flex items-center gap-2.5">
            <span className="grid size-9 place-items-center rounded-xl bg-linear-to-br from-sky-500 to-sky-700 text-white">
              <CloudSun className="size-5" aria-hidden />
            </span>
            <span className="leading-tight">
              <span className="block font-bold">AgentWeather</span>
              <span className="block text-xs text-muted">Karachi, Pakistan</span>
            </span>
          </Link>
          <nav aria-label="Main" className="ml-auto hidden gap-1 md:flex">
            {PAGES.map(({ href, label }) => (
              <Link key={href} href={href} aria-current={path === href ? "page" : undefined}
                className={`rounded-lg px-3 py-2 text-sm font-medium transition-colors ${item(href)} ${path === href ? "bg-card shadow-(--shadow)" : ""}`}>
                {label}
              </Link>
            ))}
          </nav>
          <div className="ml-auto flex gap-2 md:ml-0">
            <a href={REPO} target="_blank" rel="noreferrer" aria-label="Source code on GitHub"
              className="grid size-11 place-items-center rounded-xl border border-line text-muted transition-colors hover:text-fg">
              <Code className="size-5" aria-hidden />
            </a>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main id="main" className="mx-auto max-w-6xl px-4 py-5 pb-8 sm:py-7">{children}</main>

      <footer className="mx-auto max-w-6xl px-4 pb-28 text-sm text-muted md:pb-10">
        <div className="border-t border-line pt-5">
          <p>
            Weather data by <a className="underline" href="https://open-meteo.com/" target="_blank" rel="noreferrer">Open-Meteo.com</a> (CC BY 4.0),
            air pollution by <a className="underline" href="https://openweathermap.org/" target="_blank" rel="noreferrer">OpenWeather</a>.
          </p>
          <p className="mt-1">An experimental machine-learning project. For safety decisions, follow official warnings.</p>
        </div>
      </footer>

      <nav aria-label="Main" className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-5 border-t border-line bg-card/95 pb-[env(safe-area-inset-bottom)] backdrop-blur-md md:hidden">
        {PAGES.map(({ href, label, Icon }) => (
          <Link key={href} href={href} aria-current={path === href ? "page" : undefined}
            className={`flex min-h-16 flex-col items-center justify-center gap-1 text-[11px] font-medium ${item(href)}`}>
            <Icon className="size-5" aria-hidden />
            {label}
          </Link>
        ))}
      </nav>
    </DataProvider>
  );
}
