/* Loads web/src/blackout.js and prints JSON of orientation helper results (used by the pytest orientation test). */
import fs from "node:fs"; import vm from "node:vm"; import path from "node:path"; import { fileURLToPath } from "node:url";
const src = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "src", "blackout.js"), "utf8");
const ctx = vm.createContext({});
vm.runInContext(src + "\n;globalThis.__r = { top: bkPx(10, 60, 10), bottom: bkPx(0, 0, 10), ign: bkPx(31, 31, 10), cellTop60: bkCellTop(60, 10), latest: bkLatest([{x:1,y:1,age_steps:3,weight:.9},{x:1,y:1,age_steps:1,weight:.2},{x:1,y:1,age_steps:1,weight:.7},{x:2,y:2,age_steps:0,weight:1}]) };", ctx);
console.log(JSON.stringify(ctx.__r));
