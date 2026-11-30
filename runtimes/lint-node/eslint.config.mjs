// Trusted syntax/bug checks only; uploaded configs and plugins are never loaded.
export default [{
  files: ["**/*.[jJ][sS]", "**/*.[cCmM][jJ][sS]"],
  languageOptions: { ecmaVersion: "latest", sourceType: "module" },
  linterOptions: { noInlineConfig: true },
  rules: {
    "constructor-super": "error", "for-direction": "error",
    "no-async-promise-executor": "error", "no-constant-binary-expression": "error",
    "no-dupe-args": "error", "no-dupe-class-members": "error",
    "no-dupe-else-if": "error", "no-dupe-keys": "error", "no-duplicate-case": "error",
    "no-invalid-regexp": "error", "no-loss-of-precision": "error",
    "no-setter-return": "error", "no-sparse-arrays": "error",
    "no-unused-vars": ["warn", { args: "none", caughtErrors: "none", varsIgnorePattern: "^_" }],
    "no-unexpected-multiline": "error", "no-unreachable": "error",
    "no-unreachable-loop": "error", "use-isnan": "error", "valid-typeof": "error"
  }
}, {
  files: ["**/*.[cC][jJ][sS]"],
  languageOptions: { sourceType: "commonjs" }
}];
