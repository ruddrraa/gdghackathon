import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SOURCELOCK",
  description: "SOURCELOCK — AI answers locked to your sources. Zero hallucination by design.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
