/* Every test file starts with an English computer, as on GitHub's runners. Node 21+ has a global navigator whose language is the
   operating system's (zh-TW on a Taiwanese Windows), and the app opens a first start in that language (store.ts loadPrefs), so a test
   that reads English interface text failed on such a PC only. A test that wants another language still redefines these. */
if (globalThis.navigator) {
  Object.defineProperty(globalThis.navigator, 'language', { value: 'en-US', configurable: true });
  Object.defineProperty(globalThis.navigator, 'languages', { value: Object.freeze(['en-US']), configurable: true });
}
