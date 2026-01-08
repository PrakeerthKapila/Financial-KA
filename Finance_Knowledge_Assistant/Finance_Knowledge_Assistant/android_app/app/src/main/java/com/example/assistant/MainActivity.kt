package com.example.assistant

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.launch
import android.widget.*

class MainActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val input = findViewById<EditText>(R.id.inputText)
        val output = findViewById<TextView>(R.id.chatOutput)
        val send = findViewById<Button>(R.id.sendBtn)

        send.setOnClickListener {
            val question = input.text.toString()

            if (question.isNotBlank()) {
                lifecycleScope.launch {
                    output.append("\n\n🧑 You: $question")
                    output.append("\n🤖 AI: (response from backend)")
                    input.text.clear()
                }
            }
        }
    }
}
