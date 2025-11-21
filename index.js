require('dotenv').config();
const { PDFParse } = require("pdf-parse");
const { HfInference } = require("@huggingface/inference");
const { ChromaClient } = require("chromadb");
const { DefaultEmbeddingFunction } = require('@chroma-core/default-embed');
const foodItems = require('./FoodDataSet.js');

const HF_API_KEY = process.env.HF_API_KEY;
// const collectionName = process.env.CHROMA_COLLECTION;
const collectionName = 'recipe_food';
const default_ef = new DefaultEmbeddingFunction();
const filePath = "Chocolate-torte-Recipe.pdf";

const client = new ChromaClient({
    ssl: false,
    host: "localhost",
    port: 8000,
    headers: {}
});

const hf = new HfInference(HF_API_KEY);

const extractTextFromPDF = async (filePath) => {
    try {
        // const dataBuffer = fs.readFileSync(filePath);
        const parser = new PDFParse({ url: filePath });
        const data = await parser.getText();
        const text = data.text.replace(/\n/g, " ").replace(/ +/g, " ");
        return text;
    } catch (err) {
        console.error("Error extracting text from PDF:", err);
        throw err;
    }
};

const convertTextToEmbedding = async (text) => {
    try {
        const result = await hf.featureExtraction({
          model: "sentence-transformers/all-MiniLM-L6-v2",
          inputs: text,
        });
        // console.log("Embedding Result:", result);
        return result; // Return the embedding array
    } catch (err) {
        console.error("Error converting text to embeddings:", err);
        throw err;
    }
};

async function generateEmbeddings(texts) {
    const results = await hf.featureExtraction({
        model: "sentence-transformers/all-MiniLM-L6-v2",
        inputs: texts,
    });
    return results;
}

async function classifyText(text, labels) {
    const response = await hf.zeroShotClassification({
        model: "facebook/bart-large-mnli",
        inputs: text,
        parameters: {
            candidate_labels: labels
        }
    });

    return response;
}

async function extractFilterCriteria(query) {
    const criteria = { diet: null, cuisine: null };
    const dietLabels = ["vegan", "non-vegan", "vegetarian", "non-vegetarian", "pescatarian", "omnivore", "paleo", "ketogenic"];
    const cuisineLabels = ["chinese", "indian", "japanese"];
    const dietResult = await classifyText(query, dietLabels);
    const highestDietScoreLabel = dietResult.label;
    const dietScore = dietResult.score;
    // Only apply diet criteria if the score is very high (e.g., > 0.8)
    if (dietScore > 0.8) {
        criteria.diet = highestDietScoreLabel;
    } else {
        const cuisineResult = await classifyText(query, cuisineLabels);
        const highestCuisineScoreLabel = cuisineResult.label;
        const cuisineScore = cuisineResult.score;
        // Only apply cuisine criteria if the score is very high (e.g., > 0.8)
        if (cuisineScore > 0.8) {
            criteria.cuisine = highestCuisineScoreLabel;
        }
    }
    console.log('Extracted Filter Criteria:', criteria);
    return criteria;
}

async function performSimilaritySearch(collection, queryTerm, filterCriteria) {
    try {
        const queryEmbedding = await generateEmbeddings([queryTerm]);
        console.log(filterCriteria);
        const results = await collection.query({
            collection: collectionName,
            queryEmbeddings: queryEmbedding,
            n: 5,
        });
        if (!results || results.length === 0) {
            console.log(`No food items found similar to "${queryTerm}"`);
            return [];
        }
        let topFoodItems = results.ids[0].map((id, index) => {
            return {
                id,
                score: results.distances[0][index],
                food_name: foodItems.find(item => item.food_id.toString() === id).food_name,
                food_description: foodItems.find(item => item.food_id.toString() === id).food_description
            };
        }).filter(Boolean);
        return topFoodItems.sort((a, b) => a.score - b.score);
    } catch (error) {
        console.error("Error during similarity search:", error);
        return [];
    }
}

const promptUserInput = (query) => {
    const rl = readline.createInterface({
        input: process.stdin,
        output: process.stdout,
    });

    return new Promise((resolve) =>
        rl.question(query, (answer) => {
            rl.close();
            resolve(answer);
        })
    );
};

const extractIngredients = (text) => {
    const ingredientsPattern = /Ingredients([\s\S]+?)For /i;
    const ingredientsMatch = ingredientsPattern.exec(text);
    if (ingredientsMatch) {
        return ingredientsMatch[1].split(/[^a-zA-Z0-9]+/).map(item => item.trim().toLowerCase()).filter(item => item.length > 0);
    }
    return [];
};

const storeEmbeddingsInChromaDB = async (foodItems) => {
    const foodEmbeddings = [];

    const metadatas = foodItems.map(() => ({})); // Empty metadata objects

    for (const item of foodItems) {
        const embedding = await generateEmbeddings(item.food_ingredients.join(' ').toLowerCase());
        foodEmbeddings.push(embedding);
        // console.log(item.food_ingredients);
    }

    const ids = foodItems.map((_, index) => index.toString());
    const foodTexts = foodItems.map(item => item.food_name);
    try {
        const collection = await client.getOrCreateCollection({ name: collectionName });
        await collection.add({
            ids: ids,
            documents: foodTexts,
            embeddings: foodEmbeddings
        });
        console.log("Stored embeddings in Chroma DB.");
    } catch (error) {
        console.error("Error storing embeddings in Chroma DB:", error);
        throw error;
    }
};

const main = async () => {
    try {

        await storeEmbeddingsInChromaDB(foodItems);

        // Extract and process the recipe PDF
        const filePath = await promptUserInput("Enter the path to the recipe PDF: ");
        const text = await extractTextFromPDF(filePath);
        const ingredients = extractIngredients(text);
  
        if (ingredients.length > 0) {

            console.log("Extracted Ingredients:", ingredients);
  
            // Generate embedding for the extracted ingredients
            const recipeEmbedding = await generateEmbeddings(ingredients.join(' ').toLowerCase());
  
            // Query Chroma DB for similar recipes
            const collection = await chroma.getCollection({ name: collectionName });
            const results = await collection.query({
                queryEmbeddings: [recipeEmbedding],
                n: 5, // Get top 5 similar items
            });
  
            // console.log("Chroma DB Query Results:", results);
            if (results.ids.length > 0 && results.ids[0].length > 0) {
                console.log("Recommended Recipes:");
                results.ids[0].forEach((id, index) => {
                    const recommendedItem = foodItems[parseInt(id)];
                    console.log(`Top ${index + 1} Recommended Item ==> ${recommendedItem.food_name}`);
                });
            } else {
              console.log("No similar recipes found.");
            }
        } else {
            console.log("No ingredients found in the recipe.");
        }

    } catch (err) {

      console.error("An error occurred:", err);

    }
};

// async function main() {
//     const query ="I want to eat vegan food";
//     try {
// 
//         const collection = await client.getOrCreateCollection({
//             name: collectionName,
//             embeddingFunction: default_ef
//         });
// 
//         const uniqueIds = new Set();
//         foodItems.forEach((food, index) => {
//             while (uniqueIds.has(food.food_id.toString())) {
//                 food.food_id = `${food.food_id}_${index}`;
//             }
//             uniqueIds.add(food.food_id.toString());
//         });
// 
//         const foodTexts = foodItems.map((food) => `${food.food_name}. ${food.food_description}. Ingredients: ${food.food_ingredients.join(", ")}`);
//         const embeddingsData = await generateEmbeddings(foodTexts);
// 
//         const results = await collection.upsert({
//             ids: foodItems.map((food) => food.food_id.toString()),
//             documents: foodTexts,
//             embeddings: embeddingsData,
//         });
// 
//         const filterCriteria = await extractFilterCriteria(query);
// 
//         // console.log('Filter Criteria:', filterCriteria);
//         const initialResults = await performSimilaritySearch(collection, query, filterCriteria);
//         initialResults.slice(0, 5).forEach((item, index) => {
//             console.log(`Top ${index + 1} Recommended Food Name: ${item.food_name}`);
//         });
//     } catch (error) {
//         console.error("Error:", error);
//     }
// }

main();