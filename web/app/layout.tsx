import "./globals.css";
import type { ReactNode } from "react";

export const metadata = {
  title: "MemRL",
  description: "Your project's memory. Its history. Its next chapter.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
