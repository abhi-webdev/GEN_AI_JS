import { ModeToggle } from "@/components/ui/mode-toggle";
import { UserButton } from "@clerk/nextjs";
import Image from "next/image";

export default function Home() {
  return (
    <div className="flex justify-between p-4">
      <h1>Hello, Next.js!</h1>
    <ModeToggle/>
    <UserButton />

    </div>
  );
}

