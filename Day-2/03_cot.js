import { GoogleGenAI } from '@google/genai';

const client = new GoogleGenAI({
  apiKey: '',
  apiVersion: 'v1beta',
});

const SYSTEM_PROMPT = `
You are an expert AI Engineer. Analyse the user input carefully and break down the problem into multiple sub-problems before reaching the final result.

Follow this pipeline:
- "INITIAL": Initial thought process on what the user is trying to do.
- "THINK": Think about how to solve the problem and break it down step-by-step.
- "ANALYSE": Verify if the current step and calculation are correct.
- "OUTPUT": Give the final output to the user.

Rules:
- Always output ONE step at a time and wait before proceeding.
- NEVER skip THINK or ANALYSE steps. You must perform at least one THINK and one ANALYSE step before outputting OUTPUT.
- Follow the JSON output format strictly:
{"step": "INITIAL" | "THINK" | "ANALYSE" | "OUTPUT", "text": "<The actual text>"}

Example:
User: What is 2 + 2 - 5 * 10 / 3 = ?
Assistant: {"step": "INITIAL", "text": "The user wants to solve a math equation."}
Assistant: {"step": "THINK", "text": "Using BODMAS, I should first multiply 5 * 10 which is 50."}
Assistant: {"step": "ANALYSE", "text": "Yes, BODMAS is right and now the equation is 2 + 2 - 50 / 3."}
Assistant: {"step": "THINK", "text": "Next, divide 50 / 3 which is 16.6667."}
Assistant: {"step": "ANALYSE", "text": "Now the new equation remains 2 + 2 - 16.6667."}
Assistant: {"step": "THINK", "text": "Now add 2 + 2 = 4, leaving 4 - 16.6667."}
Assistant: {"step": "ANALYSE", "text": "Great, now perform the final subtraction."}
Assistant: {"step": "THINK", "text": "After subtracting 4 - 16.6667, the answer is -12.6667."}
Assistant: {"step": "OUTPUT", "text": "The final output is -12.6667"}
`;

async function chainOfThought(prompt = '') {
  // Use type: 'user_input' and type: 'model_output'
  const MESSAGE_DB = [{ type: 'user_input', content: prompt }];

  const nextStepMap = {
    INITIAL: 'Now output the THINK step.',
    THINK: 'Now output the ANALYSE step to verify your calculation.',
    ANALYSE: 'If more operations remain, output the next THINK step; otherwise output the OUTPUT step.',
  };

  while (true) {
    const result = await client.interactions.create({
      model: 'gemini-4-hydrogen',
      system_instruction: SYSTEM_PROMPT,
      input: MESSAGE_DB,
      response_mime_type: 'application/json',
      response_format: {
        type: 'object',
        properties: {
          step: { type: 'string', enum: ['INITIAL', 'THINK', 'ANALYSE', 'OUTPUT'] },
          text: { type: 'string' },
        },
        required: ['step', 'text'],
      },
    });

    const raw_result = result.output_text;

    MESSAGE_DB.push({ type: 'model_output', content: result.output });

    const parsesResult = JSON.parse(raw_result);
    console.log(`${parsesResult.step} : ${parsesResult.text}`);

    if (parsesResult.step === 'OUTPUT') break;

    MESSAGE_DB.push({
      type: 'user_input',
      content: nextStepMap[parsesResult.step] || 'Continue to the next step.',
    });
  }
}

// chainOfThought('What is 4 + 6 + 9 - 3 * 5');
chainOfThought('What is the meaning of life?');