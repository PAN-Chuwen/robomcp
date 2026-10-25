import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const sans = Geist({ subsets: ["latin"], variable: "--font-geist-sans" });
const mono = Geist_Mono({ subsets: ["latin"], variable: "--font-geist-mono" });

export const metadata: Metadata = {
  title: { default: "RoboMCP", template: "%s · RoboMCP" },
  description: "Evaluation and replay for embodied-agent harnesses",
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: dark)", color: "#0a0c0c" },
    { media: "(prefers-color-scheme: light)", color: "#f6f7f7" },
  ],
};

export default function RootLayout({ children, sidebar }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`}>
      <body className="min-h-dvh">
        <div className="app-shell">
          {sidebar}
          <div className="min-w-0">{children}</div>
        </div>
      </body>
    </html>
  );
}
