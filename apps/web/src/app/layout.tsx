import type { Metadata } from "next";
import "./globals.css";
import { Nav } from "@/components/Nav";

export const metadata: Metadata = {
  title: "ARIES Patent Studio",
  description: "Agentic patent drafting workflow: replay, live review, retrieval and evaluation",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="tr">
      <body>
        <Nav />
        <main className="page">{children}</main>
      </body>
    </html>
  );
}
