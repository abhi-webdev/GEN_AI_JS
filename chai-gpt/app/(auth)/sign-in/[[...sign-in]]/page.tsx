import { SignIn } from "@clerk/nextjs";
import { Suspense } from "react";

export default function Page() {
  return (
    <div className="flex min-h-screen items-center justify-center">
      <Suspense fallback={<p>Loading...</p>}>
        <SignIn forceRedirectUrl="/" />
      </Suspense>
    </div>
  );
}
