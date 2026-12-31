import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ARIES Patent Drafting Workspace",
  description: "Sequential research workspace for the agentic patent drafting workflow (live checkpoints, saved replay, independent evaluation)",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="tr">
      <body>{children}</body>
    </html>
  );
}
