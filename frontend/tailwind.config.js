/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        obsidian: "#040814",
        navy: "#0a1124",
        card: "#0e172f",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      boxShadow: {
        glowCyan: "0 0 28px rgba(34, 211, 238, 0.22)",
        glowPurple: "0 0 28px rgba(168, 85, 247, 0.22)",
        glowRed: "0 0 28px rgba(244, 63, 94, 0.28)",
      },
    },
  },
  plugins: [],
};
