import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Geo Intelligence Platform",
  description: "Satellite before/after change-detection dashboard",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
