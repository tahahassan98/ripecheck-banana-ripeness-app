package com.ripecheck.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.tensorflow.lite.Interpreter
import com.ripecheck.app.ui.theme.RipeCheckTheme
import java.nio.ByteBuffer
import java.nio.ByteOrder

// confidence = -1 means "do not show a confidence line"
data class Prediction(val stage: String, val confidence: Int, val tip: String, val color: Color)

const val BANANA_CLASS = 954
const val GATE_FLOOR = 0.01f        // below this: definitely not a banana
const val BANANA_THRESHOLD = 0.05f  // normal photos need at least this
const val DARK_LIMIT = 0.45f        // share of near-black pixels => not eatable

sealed class Outcome {
    object NotBanana : Outcome()
    data class Result(val prediction: Prediction) : Outcome()
}

fun loadModel(context: Context, fileName: String): Interpreter {
    val bytes = context.assets.open(fileName).readBytes()
    val buffer = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
    buffer.put(bytes)
    buffer.rewind()
    return Interpreter(buffer)
}

// Share of the banana pixels that are nearly black (same rule as dark_test.py)
fun darkShare(pixels: IntArray): Float {
    var foreground = 0
    var dark = 0
    for (p in pixels) {
        val r = (p shr 16) and 0xFF
        val g = (p shr 8) and 0xFF
        val b = p and 0xFF
        val v = maxOf(r, g, b)
        val mn = minOf(r, g, b)
        val s = if (v > 0) (v - mn) * 255f / v else 0f
        if (s > 60f || v < 90) foreground++
        if (v < 60) dark++
    }
    return if (foreground == 0) 0f else dark.toFloat() / foreground
}

class Classifier(context: Context) {
    private val gate: Interpreter = loadModel(context, "gate.tflite")
    private val interpreter: Interpreter = loadModel(context, "ripecheck.tflite")
    private val labels: List<String> =
        context.assets.open("labels.txt").bufferedReader().readLines()
            .map { it.trim() }.filter { it.isNotEmpty() }

    fun classify(bitmap: Bitmap): Outcome {
        val size = 224
        val scaled = Bitmap.createScaledBitmap(bitmap, size, size, true)
        val pixels = IntArray(size * size)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        val input = ByteBuffer.allocateDirect(4 * size * size * 3).order(ByteOrder.nativeOrder())
        for (p in pixels) {
            input.putFloat(((p shr 16) and 0xFF).toFloat())
            input.putFloat(((p shr 8) and 0xFF).toFloat())
            input.putFloat((p and 0xFF).toFloat())
        }

        // Step 1: is it a banana at all?
        input.rewind()
        val gateOut = Array(1) { FloatArray(1000) }
        gate.run(input, gateOut)
        val bananaScore = gateOut[0][BANANA_CLASS]
        if (bananaScore < GATE_FLOOR) return Outcome.NotBanana

        // Step 2: is it too dark (black / rotten)?
        if (darkShare(pixels) >= DARK_LIMIT) {
            return Outcome.Result(
                Prediction(
                    "Not eatable", -1,
                    "This banana looks black and rotten. It is not recommended to eat it. " +
                            "Please check it yourself before eating.",
                    Color(0xFFB71C1C)
                )
            )
        }
        if (bananaScore < BANANA_THRESHOLD) return Outcome.NotBanana

        // Step 3: how ripe is it?
        input.rewind()
        val output = Array(1) { FloatArray(labels.size) }
        interpreter.run(input, output)
        val scores = output[0]
        var best = 0
        for (i in scores.indices) if (scores[i] > scores[best]) best = i
        val confidence = (scores[best] * 100).toInt()
        val prediction = when (labels[best]) {
            "Unripe" -> Prediction("Unripe", confidence,
                "Not ready yet. Leave it on the counter for a few days.", Color(0xFF2E7D32))
            "Half_Ripe" -> Prediction("Half-ripe", confidence,
                "Almost there. Ready in a day or two, or eat it now if you like it firm.", Color(0xFF9E9D24))
            "Ripe" -> Prediction("Ripe", confidence,
                "Perfect! Ready to eat now.", Color(0xFFF9A825))
            else -> Prediction("Overripe", confidence,
                "Very soft and sweet. Eat it today or use it in a smoothie or banana bread.", Color(0xFF8D6E63))
        }
        return Outcome.Result(prediction)
    }
}

fun loadBitmap(context: Context, uri: Uri): Bitmap? =
    context.contentResolver.openInputStream(uri)?.use {
        BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = 2 })
    }

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            RipeCheckTheme {
                RipeCheckScreen()
            }
        }
    }
}

@Composable
fun RipeCheckScreen() {
    val context = LocalContext.current
    val classifier = remember { runCatching { Classifier(context) }.getOrNull() }
    var bitmap by remember { mutableStateOf<Bitmap?>(null) }
    var prediction by remember { mutableStateOf<Prediction?>(null) }
    var notBanana by remember { mutableStateOf(false) }

    fun analyse(bmp: Bitmap?) {
        if (bmp != null && classifier != null) {
            bitmap = bmp
            when (val outcome = classifier.classify(bmp)) {
                is Outcome.NotBanana -> {
                    prediction = null
                    notBanana = true
                }
                is Outcome.Result -> {
                    prediction = outcome.prediction
                    notBanana = false
                }
            }
        }
    }

    val gallery = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        if (uri != null) analyse(loadBitmap(context, uri))
    }
    val camera = rememberLauncherForActivityResult(
        ActivityResultContracts.TakePicturePreview()
    ) { bmp: Bitmap? -> analyse(bmp) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .systemBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(20.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text("RipeCheck", fontSize = 34.sp, fontWeight = FontWeight.Bold)
        Text("Is my banana ready to eat?", fontSize = 16.sp)
        Spacer(Modifier.height(20.dp))

        val shown = bitmap
        if (shown != null) {
            Image(
                bitmap = shown.asImageBitmap(),
                contentDescription = "Banana photo",
                modifier = Modifier.fillMaxWidth().height(260.dp)
            )
        } else {
            Text(
                "Take or choose a photo of one banana on a plain background.",
                textAlign = TextAlign.Center
            )
        }
        Spacer(Modifier.height(20.dp))

        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Button(onClick = { camera.launch(null) }) { Text("Take photo") }
            Button(onClick = {
                gallery.launch(
                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                )
            }) { Text("Choose photo") }
        }
        Spacer(Modifier.height(24.dp))

        if (classifier == null) {
            Text("The model file could not be loaded.", color = Color.Red)
        }
        if (notBanana) {
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = Color(0xFF616161))
            ) {
                Column(Modifier.padding(20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    Text("Not a banana", fontSize = 26.sp, fontWeight = FontWeight.Bold, color = Color.White)
                    Spacer(Modifier.height(8.dp))
                    Text(
                        "This doesn't look like a banana. Please take or choose a photo of one banana.",
                        color = Color.White,
                        textAlign = TextAlign.Center
                    )
                }
            }
        }
        val result = prediction
        if (result != null) {
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = result.color)
            ) {
                Column(Modifier.padding(20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(result.stage, fontSize = 30.sp, fontWeight = FontWeight.Bold, color = Color.White)
                    if (result.confidence >= 0) {
                        Text("Confidence: ${result.confidence}%", color = Color.White)
                    }
                    Spacer(Modifier.height(8.dp))
                    Text(result.tip, color = Color.White, textAlign = TextAlign.Center)
                }
            }
        }
    }
}