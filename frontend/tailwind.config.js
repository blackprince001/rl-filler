/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      // Both themes live in index.css; these names switch with them.
      colors: {
        page: "var(--page)",
        tile: "var(--tile)",
        press: "var(--press)",
        soft: "var(--soft)",
        raised: "var(--raised)",
        ink: "var(--ink)",
        muted: "var(--muted)",
        you: "var(--you)",
        them: "var(--them)",
        bad: "var(--bad)",
      },
      boxShadow: {
        raised: "0 1px 2px rgb(40 30 15 / 0.08), 0 2px 8px rgb(40 30 15 / 0.06)",
        pop: "0 4px 12px rgb(40 30 15 / 0.08), 0 16px 48px rgb(40 30 15 / 0.18)",
      },
      fontFamily: {
        sans: ["Dosis", "system-ui", "sans-serif"],
        display: ["DynaPuff", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};
