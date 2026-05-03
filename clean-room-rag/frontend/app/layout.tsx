import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Clean Room RAG",
  description: "Research answers grounded in sources. Zero hallucination by design.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
