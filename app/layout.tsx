import type { Metadata } from "next"
import { Geist, Geist_Mono } from "next/font/google"
import { headers } from "next/headers"
import "./globals.css"

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
})

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
})

const title = "FidelityTTT Lab | Multi-Fidelity Scientific Discovery"
const description =
  "A live research prototype for cost-aware scientific discovery under biased experimental proxies."

export async function generateMetadata(): Promise<Metadata> {
  const requestHeaders = await headers()
  const host =
    requestHeaders.get("x-forwarded-host") ??
    requestHeaders.get("host") ??
    "localhost:3000"
  const protocol =
    requestHeaders.get("x-forwarded-proto") ??
    (host.startsWith("localhost") ? "http" : "https")
  const metadataBase = new URL(`${protocol}://${host}`)
  const imageUrl = new URL("/og.png", metadataBase).toString()

  return {
    metadataBase,
    title,
    description,
    applicationName: "FidelityTTT Lab",
    keywords: [
      "multi-fidelity optimization",
      "scientific discovery",
      "test-time learning",
      "proxy calibration",
    ],
    icons: {
      icon: "/og.png",
      shortcut: "/og.png",
    },
    openGraph: {
      type: "website",
      title,
      description,
      images: [
        {
          url: imageUrl,
          width: 1200,
          height: 630,
          alt: "FidelityTTT evidence pipeline from cheap proxies to verified reference evidence",
        },
      ],
    },
    twitter: {
      card: "summary_large_image",
      title,
      description,
      images: [imageUrl],
    },
  }
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  return (
    <html lang="en">
      <body className={`${geistSans.variable} ${geistMono.variable}`}>
        {children}
      </body>
    </html>
  )
}
