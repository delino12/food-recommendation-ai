require('dotenv').config();
const { connectToMongoDB, closeMongoDBConnection, MONGO_COLLECTION } = require('./util');
const { HfInference } = require("@huggingface/inference");

const { ChromaClient } = require("chromadb");
const client = new ChromaClient();

const HF_API_KEY = process.env.HF_API_KEY;
const hf = new HfInference(HF_API_KEY);

const foodItems = require('./FoodDataSet.js');

const collectionName = MONGO_COLLECTION;

function cosineSimilarity(vecA, vecB) {
    const dotProduct = vecA.reduce((sum, val, i) => sum + val * vecB[i], 0);
    const magnitudeA = Math.sqrt(vecA.reduce((sum, val) => sum + val * val, 0));
    const magnitudeB = Math.sqrt(vecB.reduce((sum, val) => sum + val * val, 0));
    return dotProduct / (magnitudeA * magnitudeB);
}

async function classifyText(text, labels) {

    const responses = await hf.zeroShotClassification({
        model: "facebook/bart-large-mnli",
        inputs: text, 
        parameters: {
            candidate_labels: labels,
        },
    });

    return responses[0];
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

async function generateEmbeddings(texts) {
    const results = await hf.featureExtraction({
        model: "sentence-transformers/all-MiniLM-L12-v2",
        inputs: texts,
    });

    return results;
}

// async function performSimilaritySearchViaChromaDB(collection, queryTerm, filterCriteria) {
//     try {
//         const queryEmbedding = await generateEmbeddings([queryTerm]);
//         console.log(filterCriteria);
//       
//         const results = await collection.query({
//             collection: collectionName,
//             queryEmbeddings: queryEmbedding,
//             n: 5,
//         });
//   
//         if (!results || results.length === 0) {
//             console.log(`No food items found similar to "${queryTerm}"`);
//             return [];
//         }
//   
//         let topFoodItems = results.ids[0].map((id, index) => {
//             return {
//                 id,
//                 score: results.distances[0][index],
//                 food_name: foodItems.find(item => item.food_id.toString() === id).food_name,
//                 food_description: foodItems.find(item => item.food_id.toString() === id).food_description
//             };
//         }).filter(Boolean);
// 
//       return topFoodItems.sort((a, b) => a.score - b.score);
//     
//     } catch (error) {
//       
//       console.error("Error during similarity search:", error);
//       return [];
//     }
// }

async function performSimilaritySearchViaMongoDB(collection, queryTerm, filterCriteria) {
    try {
        const queryEmbedding = await generateEmbeddings([queryTerm]);
        console.log(filterCriteria);


        const documents = await collection.find({}).toArray();

        const scoredDocs = documents.map((doc) => {
            const score = cosineSimilarity(queryEmbedding, doc.embedding);
            return { ...doc, score };
        });

        scoredDocs.sort((a, b) => b.score - a.score);

        return scoredDocs.slice(0, 5);

    } catch (error) {
      
      console.error("Error during similarity search:", error);
      return [];
    }
}

async function main() {
    try {
        // Connect to MongoDB
        const db = await connectToMongoDB();
        const collection = db.collection(MONGO_COLLECTION);

        // Ensure unique IDs
//         const uniqueIds = new Set();
//         foodItems.forEach((food, index) => {
//             while (uniqueIds.has(food.food_id.toString())) {
//                 food.food_id = `${food.food_id}_${index}`;
//             }
//             uniqueIds.add(food.food_id.toString());
//         });
// 
//         // Prepare food texts
//         const foodTexts = foodItems.map((food) => `${food.food_name}. ${food.food_description}. Ingredients: ${food.food_ingredients.join(", ")}`);
// 
//         // Generate embeddings for all food items
//         const embeddingsData = await generateEmbeddings(foodTexts);
// 
//         // Create documents to insert
//         const documents = foodItems.map((food, index) => ({
//             food_id: food.food_id.toString(),
//             food_name: food.food_name,
//             food_description: food.food_description,
//             food_ingredients: food.food_ingredients,
//             text: foodTexts[index],
//             embedding: embeddingsData[index],
//         }));

        // Insert all documents into MongoDB
        // const result = await collection.insertMany(documents);
        // console.log(`Inserted ${result.insertedCount} food items into MongoDB.`);

        console.log(`Searching ${MONGO_COLLECTION} schema.... for vectors`);

        const query = "I want to eat vegan food";

        const filterCriteria = await extractFilterCriteria(query);
// 
//         const initialResults = await performSimilaritySearchViaMongoDB(collection, query, filterCriteria);
        // console.log(initialResults);

        // initialResults.slice(0, 5).forEach((item, index) => {
        //     console.log(`Top ${index + 1} Recommended Food Name ==>, ${item.food_name}`);
        // });

    } catch (error) {
      console.error("Error:", error);
    }
}

main();