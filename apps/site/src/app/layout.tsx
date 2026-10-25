import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Valid-But-Wrong — a CRC doesn't mean the telemetry is true",
  description:
    "Valid-But-Wrong catches telemetry that passes every integrity check but describes physically impossible motion, and fights an AI attacker trained to fool it. Cal Hacks 13.0.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
