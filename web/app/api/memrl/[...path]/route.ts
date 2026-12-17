import { NextRequest, NextResponse } from "next/server";

async function proxy(request: NextRequest, context: { params: { path: string[] } }) {
  const target = `${process.env.MEMRL_URL || "http://127.0.0.1:8765"}/v1/os/${context.params.path.join("/")}${request.nextUrl.search}`;
  const response = await fetch(target, {
    method: request.method,
    headers: {
      "Content-Type": request.headers.get("content-type") || "application/json",
      "X-MemRL-Token": process.env.MEMRL_TOKEN || "",
    },
    body: request.method === "GET" || request.method === "HEAD" ? undefined : await request.text(),
  });
  const text = await response.text();
  return new NextResponse(text, { status: response.status, headers: { "content-type": "application/json" } });
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const PATCH = proxy;
export const DELETE = proxy;
