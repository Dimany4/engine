import './global.css';
import { RootProvider } from '@hanzo/docs-ui/provider';
import type { ReactNode } from 'react';

export const metadata = {
  title: { template: '%s | Hanzo Engine', default: 'Hanzo Engine' },
  description: 'Fast, pure-Rust LLM inference engine for Zen 1-8 across CUDA, ROCm, Metal, Vulkan, CPU, and NPU.',
};

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="antialiased">
        <RootProvider>{children}</RootProvider>
      </body>
    </html>
  );
}
