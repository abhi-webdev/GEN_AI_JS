import { GoogleGenAI } from '@google/genai';
import axios  from 'axios'
import {exec} from 'child_process'

const client = new GoogleGenAI({
  apiKey: '',
  apiVersion: 'v1beta',
});

async function getWeatherData(cityName) {
  const url = `https://wttr.in/${cityName.toLowerCase()}?format=%C+%t`;
  const response = await axios.get(url, {responseType: 'text'})

  return JSON.stringify({cityName, weatherInfo: response.data})
}

async function executeCommandOnCli(cmd) {
  return new Promise((res) => {
    exec(cmd, (err, stdout, stderr) => {
      if (err) return res(`There was an error: ${err.message} ${stderr}`);
      return res(stdout || 'Command executed successfully.');
    });
  });
}

const SYSTEM_PROMPT = `
You are an expert AI Engineer. Analyse the user input carefully and break down the problem into multiple sub-problems before reaching the final result.

Follow this pipeline:
- "INITIAL": Initial thought process on what the user is trying to do.
- "THINK": Think about how to solve the problem and break it down step-by-step.
- "ANALYSE": Verify if the current step and calculation are correct.
- "TOOL_REQUEST": Use this for calling and requesting a tool. Format:
  {"step": "TOOL_REQUEST", "functionName": "getWeatherData", "input": "goa"}
- "OUTPUT": Give the final output to the user.

Available Tools:
- getWeatherData(cityName): Fetches the current weather for a given city.
- executeCommandOnCli : executeCommandOnCli(command: string): Execute the command on user device 

Rules:
- Always output ONE step at a time and wait before proceeding.
- NEVER skip THINK or ANALYSE steps. You must perform at least one THINK and one ANALYSE step before outputting OUTPUT.
- Follow the JSON output format strictly:
{"step": "INITIAL" | "THINK" | "ANALYSE" | "TOOL_REQUEST" | "OUTPUT", "text": "<The actual text>", "functionName": "<optional>", "input": "<optional>"}

Example:
User: What is the weather of Goa?
Assistant: {"step": "INITIAL", "text": "The user wants to fetch the weather information of Goa."}
Assistant: {"step": "THINK", "text": "From the available tools, I can see a tool named getWeatherData which fetches weather details for a given location."}
Assistant: {"step": "ANALYSE", "text": "We are on the right track. We should call getWeatherData with 'Goa' as the input."}
Assistant: {"step": "TOOL_REQUEST", "functionName": "getWeatherData", "input": "Goa"}
User: {"step": "TOOL_OUTPUT", "text": "The weather of Goa is sunny with 30 degrees Celsius."}
Assistant: {"step": "THINK", "text": "We received the weather data from the tool: Goa is currently sunny at 30 degrees Celsius. Now I can format a clear final response."}
Assistant: {"step": "ANALYSE", "text": "The tool output directly answers the user's question with accurate temperature and condition details. No further tool calls are needed."}
Assistant: {"step": "OUTPUT", "text": "The current weather in Goa is sunny with a temperature of 30°C."}
`;

async function chainOfThought(prompt = '') {
  const MESSAGE_DB = [{ type: 'user_input', content: prompt }];

  const nextStepMap = {
    INITIAL: 'Now output the THINK step.',
    THINK: 'Now output the ANALYSE step to verify your thought.',
    ANALYSE: 'If a tool is needed, output TOOL_REQUEST. If more thinking is needed, output THINK. Otherwise output OUTPUT.',
  };

  while (true) {
    const result = await client.interactions.create({
      model: 'gemini-3.8-flash', // 1. Valid model name
      system_instruction: SYSTEM_PROMPT,
      input: MESSAGE_DB,
      response_mime_type: 'application/json',
      response_format: {
        type: 'object',
        properties: {
          // 2. Include TOOL_REQUEST + functionName + input in schema
          step: { type: 'string', enum: ['INITIAL', 'THINK', 'ANALYSE', 'TOOL_REQUEST', 'OUTPUT'] },
          text: { type: 'string' },
          functionName: { type: 'string' },
          input: { type: 'string' },
        },
        required: ['step'],
      },
    });

    const raw_result = result.output_text;

    MESSAGE_DB.push({ type: 'model_output', content: result.output });

    const parsedResult = JSON.parse(raw_result);
    console.log(`${parsedResult.step} : ${parsedResult.text || `${parsedResult.functionName}(${parsedResult.input})`}`);

    if (parsedResult.step === 'OUTPUT') break;

    if (parsedResult.step.toUpperCase() === 'TOOL_REQUEST') {
      const { functionName, input } = parsedResult;
      switch (functionName) {
        case 'executeCommandOnCli' : {
          const toolResult = await executeCommandOnCli(input);
          MESSAGE_DB.push({
            type: 'user_input',
            content: JSON.stringify({
              step: 'TOOL_OUTPUT',
              text: toolResult,
            }),
          });

          continue
        }

        case 'getWeatherData': {
          const toolResult = await getWeatherData(input);
          console.log(`TOOL_OUTPUT : ${toolResult}`);

          // 3. Use type: 'user_input' (not role: 'developer')
          MESSAGE_DB.push({
            type: 'user_input',
            content: JSON.stringify({
              step: 'TOOL_OUTPUT',
              text: toolResult,
            }),
          });
          continue;
        }
      }
    }

    // 4. Fixed variable name: parsedResult (not parsesResult)
    MESSAGE_DB.push({
      type: 'user_input',
      content: nextStepMap[parsedResult.step] || 'Continue to the next step.',
    });
  }
}

chainOfThought('What is the weather of delhi, lucknow, punjab and then write the output to a weather.txt file');