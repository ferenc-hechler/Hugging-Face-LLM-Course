public class HelloWorld {
    public static void main(String[] args) {
        if (args.length > 0) {
            String name = args[0];
            System.out.println("Hello " + name + "!");
        } else {
            System.out.println("Hello, World!");
        }
    }

    // Method to make testing easier - separate the logic from printing
    public static String getGreetingMessage(String name) {
        if (name != null && !name.isEmpty()) {
            return "Hello " + name + "!";
        } else {
            return "Hello, World!";
        }
    }
}