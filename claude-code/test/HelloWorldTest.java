import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

public class HelloWorldTest {

    @Test
    public void testGetGreetingMessageWithName() {
        // Test that the method returns correct greeting with a name
        String result = HelloWorld.getGreetingMessage("John");
        assertEquals("Hello John!", result);
    }

    @Test
    public void testGetGreetingMessageWithoutName() {
        // Test that the method returns default greeting when no name provided
        String result = HelloWorld.getGreetingMessage("");
        assertEquals("Hello, World!", result);
    }

    @Test
    public void testGetGreetingMessageWithNullName() {
        // Test that the method returns default greeting when null name provided
        String result = HelloWorld.getGreetingMessage(null);
        assertEquals("Hello, World!", result);
    }

    @Test
    public void testMainMethodWithArgument() {
        // Test that main method runs without exception with argument
        assertDoesNotThrow(() -> {
            HelloWorld.main(new String[]{"Jane"});
        });
    }

    @Test
    public void testMainMethodWithoutArgument() {
        // Test that main method runs without exception without argument
        assertDoesNotThrow(() -> {
            HelloWorld.main(new String[]{});
        });
    }
}