Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 2 items.

=== ITEM id=76ed3332ac4952c9 ===
Gold sentences and facts:
Sentence 0: So they could be used to build solar panels that soak up sunlight well in different conditions.
  Fact 0.0: The materials could be used to build solar panels.
  Fact 0.1: Those solar panels would soak up sunlight well in different conditions.
Sentence 1: Bawendi said he was not thinking about the possible applications of his work when he started researching quantum dots.
  Fact 1.0: Bawendi said he was not thinking about the possible applications of his work when he started researching quantum dots.

Retrieved items:
<item 1>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
This opened up a world of possible uses for the dots.

For one thing, quantum dots can be used to subtly change the color of LED lights. This can dramatically improve the lights’ energy efficiency.

Quantum dots are also useful in medicine. They can be injected into the body and attached to cells from the body’s immune system. Such cells swarm cancerous
tissues. By tagging the cells with fluorescent quantum dots, surgeons can spot even hard-to-see tumors inside the body.

Quantum dots can also be tuned to absorb different colors of light. So they could be used to build solar panels that soak up sunlight well in different
conditions. The dots may even be used to build quantum computers. Such computers promise to run much faster than any normal computer ever could.

This year’s chemistry Nobel is well-deserved, says Warren Chan. He’s a biomedical engineer and chemist at the University of Toronto in Canada. “They’re the ones
who built the foundation,” Chan says of the winners.
</item 1>

<item 2>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Quantum dots are tiny inorganic particles that glow a range of colors from red to blue when exposed to light. The color they emit depends upon the size of the
particle.

Scientists can engineer the dots from materials that include gold to graphene to cadmium, and create their color by controlling their size. The tiniest
particles, in which electrons are most tightly confined, emit blue light. Slightly larger particles, in which electrons bounce around a longer wavelength, emit
red light.

Chemists sometimes compare the size of the particle itself to a confining box.

The underlying “particle in a box” theory of quantum mechanics was first described nearly a century ago. But it wasn’t until several decades later that
scientists could manufacture quantum dots in a lab.
</item 2>

<item 3>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
But making quantum dots for specific uses would require precisely controlling the dots’ size.

Educators and Parents, Sign Up for The Cheat Sheet Weekly updates to help you use Science News Explores in the learning environment Client key* E-mail Address*
Go Thank you for signing up! There was a problem signing you up.

A decade later, Bawendi devised a method to do just that. His technique allowed him to stop the growth of tiny crystals in a solution when they reached a
desired size. Here’s how it worked. He first injected chemicals into a solution that instantly formed tiny crystals. Then, he tweaked the temperature of the
solution to halt the crystals’ growth.

“I’m deeply honored and surprised and shocked by the announcement this morning,” Bawendi said October 4. He spoke at an MIT news conference. “I’m especially
honored to share this with Lou Brus,” Bawendi said of his mentor. “I tried to emulate his scholarship and his mentoring style as a professor myself when I came
to MIT.”
</item 3>

<item 4>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
“I certainly was not expecting this,” Brus said.

Brus said he was glad to see recognition for the area of chemistry he practices. The practical applications of quantum dots, like creating the colors in
flatscreen TVs, are something he was hoping for when he started the work decades ago, he said.

“Basic research is extremely hard to predict exactly how it’s going to work out,” Brus said. “It’s more for the knowledge base than it is for the actual
materials. But in this case, it’s both.”

Ekimov is the former chief scientist at Nanocrystals Technology, a company based in New York where he started working in 1999. The Swedish academy credited him
with demonstrating in the early 1980s that the size of copper chloride nanoparticles affected the colors in glass.

“It was really nice that we got it after 40 years of work,” Ekimov told the AP.
</item 4>

<item 5>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
“They’re the ones who built the foundation,” Chan says of the winners. “I’m really happy that the field is getting credit for really changing the world.”

Chan and his colleagues found one of the first uses for quantum dots in the 1990s. Their group used quantum dots to tag cells in lab experiments. But the Nobel
committee doesn’t just look at past impacts of a discovery, Chan notes. They also consider the effects a discovery may have in the future. And quantum dots
could have a whole medley of uses not yet explored. Chan’s team, for instance, is now using quantum dots to detect infections such as flu and HIV.

“I was absolutely thrilled to see this,” says Judith Giordan. She’s the president of the American Chemical Society. “We have three people recognized who brought
this technology from a dream, a hope, a theoretical construct … all the way through synthesis and manufacture.”
</item 5>

<item 6>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
“I tried to emulate his scholarship and his mentoring style as a professor myself when I came to MIT.”

Bawendi started working on quantum dots after meeting Brus. The two worked at Nokia Bell Labs, headquartered in Murray Hill, N.J. There, researchers needed
high-quality quantum dots to study the physics of nanoparticles.

“It wasn’t because I wanted to make the best quantum dots possible for application,” Bawendi said. “It was because we needed to make the best possible quantum
dots to study them.” It took years of trial and error to work out the method.

In this microscope image, quantum dots light up mouse intestines. Red and green represent proteins illuminated by fluorescing quantum dots. Provided by Thermo
Fisher Scientific. Image by Thomas Deerinck and Mark Ellisman/National Center for Microscopy and Imaging Research

Applications abound

Bawendi’s work made it possible to manufacture quantum dots with specific sizes — and therefore specific properties. This opened up a world of possible uses for
the dots.
</item 6>

<item 7>
Graph query row:
FortuneArticle: Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying
to get some sleep, basically'
FortuneDate: 2023-10-04T21:15:43+00:00
Person: Moungi Bawendi
ScienceNewsArticle: Creation of quantum dots wins 2023 chemistry Nobel
ScienceNewsDate: 2023-10-04T21:11:57+00:00
Publisher: Science News For Students
Topic: quantum dots
</item 7>

<item 8>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
But it wasn’t until several decades later that scientists could manufacture quantum dots in a lab.

In the 1980s, Ekimov, 78, and Brus, 80, honed the theory and developed early laboratory techniques for creating particles that emit varying colors by adjusting
sizes. In 1993, Bawendi, 62, developed new chemical methods for producing the particles quickly and uniformly — which soon enabled a variety of scalable
commercial applications, including in electronics displays.

Judy Giordan, president of the American Chemical Society, said she was thrilled at this year’s winners.

“What we care about a lot in chemistry is being able to make and tailor novel structures and architectures to solve problems that help people and the planet,”
Giordan said.
</item 8>

<item 9>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
Listen to this story: Have feedback on the audio version of this story? Let us know!

Typically, matter made of the same kinds of atoms arranged in the same way has the same properties. But tiny specks called quantum dots are special. They can
contain the same molecules yet have different colors and other qualities depending on their size. The ability to make a whole rainbow of quantum dots simply by
tweaking their size makes the dots highly useful. They light up TV screens and help doctors see inside the body. Now, the 2023 Nobel Prize in chemistry honors
three scientists who discovered and created quantum dots.

One of those scientists is Moungi Bawendi. He’s a chemist at the Massachusetts Institute of Technology (MIT) in Cambridge. The second winner is chemist Louis
Brus. He’s based at Columbia University in New York City. The final winner is Alexei Ekimov. This physicist now works at Nanocrystals Technology, Inc., in
Briarcliff Manor, N.Y.
</item 9>

<item 10>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Three scientists won the Nobel Prize in chemistry Wednesday for their work on quantum dots — tiny particles just a few nanometers in diameter that can release
very bright colored light and whose applications in everyday life include electronics and medical imaging.

Moungi Bawendi of MIT, Louis Brus of Columbia University, and Alexei Ekimov of Nanocrystals Technology Inc., were honored for their work with the tiny particles
that “have unique properties and now spread their light from television screens and LED lamps,” according to the Royal Swedish Academy of Sciences, which
announced the award in Stockholm.

The suspense surrounding the academy’s decision took an unusual turn when Swedish media reported the winners several hours before the prize was announced. The
advance notice apparently came from a news release sent out early by mistake.WHAT DISCOVERY WON THE NOBEL PRIZE IN CHEMISTRY?
</item 10>

<item 11>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
But at the time, it seemed impossible to actually make such particles. To do that, researchers would need a material with a perfect crystal structure. They’d
also have to be able to control the size of that tiny speck extremely precisely. So precisely, in fact, that they’d have to sculpt the particle one layer of
atoms at a time.

Then, in the early 1980s, Ekimov and Brus each showed this could be done. The two did not work together. Ekimov created quantum dots with glass. Adding copper
chloride to the glass produced tiny crystals. Ekimov then showed that the size of those crystals was linked to the color of the glass.

Brus made a similar discovery. He showed that there was a link between size and color for nanosize particles floating in a solution or in a gas.

Those discoveries stirred up intense interest in how such dots could be used. But making quantum dots for specific uses would require precisely controlling the
dots’ size.
</item 11>

<item 12>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Rigoberto Advincula, a materials chemist at Oak Ridge National Laboratory in Tennessee, said the work helped bridge the fields of physics and chemistry, adding:
“This technology is very easy to reproduce — that’s why it became so popular and so widespread.”

Today quantum dots are commonly used in electronics displays and biomedical imaging. The florescent quality of the particles allows researchers to track how
drugs are delivered within the human body, as well as to study the precise location and growth of a tumor, for example.WERE THE WINNERS ANNOUNCED PREMATURELY?

Swedish media reported hours before Wednesday’s announcement that the Royal Swedish Academy of Sciences had sent out a news release that identified Bawendi,
Brus and Ekimov as the latest Nobel laureates.

Public broadcaster SVT said the release said they were receiving the prize for the “discovery and synthesis of quantum dots.”
</item 12>

<item 13>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
The trio will split a prize of 11 million Swedish kronor, or about $1 million. The Royal Swedish Academy of Sciences announced the honor October 4.

Chemist Moungi Bawendi (left), chemist Louis Brus (middle) and physicist Alexei Ekimov (right) have split the 2023 Nobel prize in chemistry. MIT, Columbia
University, Nexdot

A new kind of material

“Quantum dots are a new class of materials, different from molecules,” said Heiner Linke. A member of the Nobel committee, he spoke at the award announcement.

Quantum dots are each a few billionths of a meter across. At such a tiny scale, their qualities are governed by the weird laws of quantum mechanics. Those
quantum laws rule that changing the dots’ size alters their properties. That includes how the dots interact with light and electricity. It also includes their
magnetic properties and at what temperature they melt.

One useful quality that changes with a quantum dot’s size is its color.
</item 13>

<item 14>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
Back when the current solar cycle began in 2019, forecasts from space weather scientists suggested that the solar maximum would arrive sometime from 2025 onward
and be relatively weak compared to past solar cycles. However, numerous warning signs early in the year, including rising sunspot numbers , powerful X-class
solar flares and changes in Earth's upper atmosphere , hinted that the solar cycle was not progressing as expected.

In June, Live Science published an exclusive, in-depth feature on the upcoming solar maximum, which revealed that the explosive peak would likely arrive by 2024
and be more active than the initial forecast suggested. And in October, space weather scientists released an updated forecast for the current solar cycle, which
is more in line with what experts told Live Science.

When solar maximum does arrive, we can expect to be bombarded with more solar storms, which will result in frequent auroral displays , radio blackouts,
potential satellite problems and disruptions to the migration patterns of some animals .
</item 14>

<item 15>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
However, much more work is needed before any concrete conclusions can be made.

'Ghost particles' could reveal hidden dark matter

Neutrinos spat out by the sun could lead us to a hidden treasure trove of dark matter. (Image credit: Artistic rendering by Christopher Dessert, Nicholas L.
Rodd, Benjamin R. Safdi, Zosia Rostomian (Berkeley Lab), based on data from the Fermi Large Area Telescope.)

The sun may be harboring hidden particles of dark matter in its fiery guts and neutrinos , or "ghost particles" that are spat out by the sun, could be the key
to finding them , a pre-print paper published in August suggested.

Dark matter is an elusive type of matter whose identity is still a mystery to scientists. Dark matter rarely interacts with regular matter or light but when it
does it is theorized to emit neutrinos, which have almost no mass and no electrical charge.
</item 15>

<item 16>
Bringing aqueous rechargeable zinc iodine batteries to the mainstream energy market (Advanced Science News, 2023-09-26T11:50:40+00:00)
This will include optimizing the production process of hydrogels as well as sourcing affordable raw materials and minimizing waste generated during the
manufacturing of these materials.

“Ensuring the safety and reliability of hydrogel-based batteries is also necessary,” Fan concluded. “Rigorous testing and evaluation of the potential
environmental impact of hydrogel electrolytes, from raw material extraction to disposal, are vital to meeting sustainability goals and gaining public trust.”

Reference: Peihua Yang, Hong Jin Fan, et al., Hetero-Polyionic Hydrogels Enable Dendrites-Free Aqueous Zn-I2 Batteries with Fast Kinetics, Advanced Materials,
(2023). DOI: 10.1002/adma.202306531

Feature image credit: danilo.alvesd on Unsplash
</item 16>

<item 17>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Asked about the leak, he said he didn’t know he’d been made a Nobel laureate until he was called by the academy.

Bawendi said he was not thinking about the possible applications of his work when he started researching quantum dots.

“The motivation really is the basic science. A basic understanding, the curiosity of how does the world work? And that’s what drives scientists and academic
scientists to do what they do,” he said.

Brus, a professor emeritus at Columbia, said he didn’t pick up the phone when the early morning call came from the Swedish academy to notify him.

“It was ringing during the night, but I didn’t answer it because I’m trying to get some sleep, basically,” he told The Associated Press. He finally saw the news
online when he got up around 6 a.m.

“I certainly was not expecting this,” Brus said.
</item 17>

<item 18>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
Otherwise, that would defeat their use in carbon capture.

Educators and Parents, Sign Up for The Cheat Sheet Weekly updates to help you use Science News Explores in the learning environment Client key* E-mail Address*
Go Thank you for signing up! There was a problem signing you up.

MXenes also cost a lot to make. The high cost of making these materials would be less important if they could withstand thousands of CO 2 capture-and-release
cycles. That way, scientists wouldn’t have to keep making new MXenes.

So far, no one has tested MXenes’ durability for stored CO 2 removal and reuse. Still, it helps that MXenes are mechanically rugged. Research has shown that
certain types can be as strong as steel.

The Riverside group’s new paper also points to a related family of nanosheets that may prove good CO 2 sponges. Made from MXenes, they’re known as MBenes,
because the “X” layer is made up of boron atoms.
</item 18>

<item 19>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
When he found it, he was “very surprised!”

Besides the two obvious lies Bankman-Fried told on the stand — about Alameda Research’s name and about “allow_negative” — I have been struck by how little he
seems to know about his own companies. Apparently, Singh, Wang, and Ellison were out there just doing whatever their little hearts desired. Because
Bankman-Fried was a CEO, but definitely not the kind that pays any attention to money at his crypto trading firm and futures exchange.
</item 19>

<item 20>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
One useful quality that changes with a quantum dot’s size is its color. Usually, “if you want to make different colors with molecules, you would choose a new
molecule,” Linke said. That is, a new set of atoms arranged in a different structure.

But changing a quantum dot’s size can change its color without changing its molecules. Quantum dots give off fluorescent light of different colors when they are
bathed in laser light. Smaller dots give off bluer light. Bigger dots give off redder light.

Dots of the same size made from different materials may give off slightly different colors. Quantum dots are usually made from semiconductors. Such materials
include graphene, selenite or metal sulfides. By adjusting the sizes and materials of quantum dots, chemists can alter their properties for a huge range of
uses.

Possible after all

Scientists suspected that nanoparticles’ sizes could alter their properties nearly a century ago. But at the time, it seemed impossible to actually make such
particles.
</item 20>
=== END ITEM id=76ed3332ac4952c9 ===

=== ITEM id=cc8620d2c3846428 ===
Gold sentences and facts:
Sentence 0: The “app store for AI” will be pushed hard as the platform to get your AI toys and tools from, and never mind Hugging Face or any open source models.
  Fact 0.0: The 'app store for AI' will be pushed hard as the platform to get AI toys and tools from
  Fact 0.1: Hugging Face is disregarded as a source of AI toys and tools
  Fact 0.2: Open source models are disregarded as a source of AI toys and tools
Sentence 1: OpenAI announced that GPT-4 with vision will become available alongside the upcoming launch of GPT-4 Turbo API.
  Fact 1.0: OpenAI announced that GPT-4 with vision will become available
  Fact 1.1: GPT-4 with vision will become available alongside the upcoming launch of the GPT-4 Turbo API

Retrieved items:
<item 1>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
ChatGPT got an overall three-star rating in the report, with its lowest ratings relating to transparency, privacy, trust and safety.

OpenAI blames DDoS attack for ChatGPT outage

OpenAI confirmed that a DDoS attack was behind outages affecting ChatGPT and its developer tools. ChatGPT experienced sporadic outages for about 24 hours,
resulting in users being unable to log into or use the service.

OpenAI debuts GPT-4 Turbo

OpenAI unveiled GPT-4 Turbo at its first-ever OpenAI DevDay conference. GPT-4 Turbo comes in two versions: one that’s strictly text-analyzing and another that
understands the context of both text and images.

GPT-4 gets a fine-tuning

As opposed to the fine-tuning program for GPT-3.5, the GPT-4 program will involve more oversight and guidance from OpenAI teams, the company says — largely due
to technical hurdles.
</item 1>

<item 2>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
OpenAI promises to defend business customers against copyright claims

Bowing to peer pressure, OpenAI it will pay legal costs incurred by customers who face lawsuits over IP claims against work generated by an OpenAI tool. The
protections seemingly don’t extend to all OpenAI products, like the free and Plus tiers of ChatGPT.

As OpenAI’s multimodal API launches broadly, research shows it’s still flawed

OpenAI announced that GPT-4 with vision will become available alongside the upcoming launch of GPT-4 Turbo API. But some researchers found that the model
remains flawed in several significant and problematic ways.

OpenAI launches API, letting developers build ‘assistants’ into their apps

At its OpenAI DevDay, OpenAI announced the Assistants API to help developers build “agent-like experiences” within their apps. Use cases range from a natural
language-based data analysis app to a coding assistant or even an AI-powered vacation planner.
</item 2>

<item 3>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
While there is a more…nefarious side to ChatGPT, it’s clear that AI tools are not going away anytime soon. Since its initial launch nearly a year ago, ChatGPT
has hit 100 million weekly active users, and OpenAI is heavily investing in it.

Prior to the leadership chaos, on November 6, OpenAI held its first developer conference: OpenAI DevDay. During the conference, it announced a slew of updates
coming to GPT, including GPT-4 Turbo (super-charged versions of GPT-4, its latest language-writing model), a multimodal API and a GPT store where users can
create and monetize their own custom versions of GPT.

GPT-4, which can write more naturally and fluently than previous models, remains largely exclusive to paying ChatGPT users. But you can access GPT-4 for free
through Microsoft’s Bing Chat in Microsoft Edge, Google Chrome and Safari web browsers.
</item 3>

<item 4>
8 predictions for AI in 2024 (TechCrunch, 2023-12-19T16:19:34+00:00)
The “app store for AI” will be pushed hard as the platform to get your AI toys and tools from, and never mind Hugging Face or any open source models. They have
an excellent model to work from, Apple’s, and will follow it all the way to the bank.

Expect more moves like that from 2024’s OpenAI as the caution and academic reserve that the previous board exerted gives way to an unseemly lust for markets and
customers.

Other major companies with AI efforts will also follow this trend (for instance, expect Gemini/Bard to horn in on a ton of Google products), but I suspect it
will be more pronounced in this case.

Agents, generated video and generated music graduate from quaint to experimental

Some niche applications of AI models will grow beyond “eh” status in 2024, including agent-based models and generative multimedia.

If AI is going to help you do more than summarize or make lists of things, it’ll need access to things like your spreadsheets, ticket buying interfaces,
transportation apps and so on.
</item 4>

<item 5>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
OpenAI reportedly delays the launch of its GPT store to 2024

According to a memo seen by Axios, OpenAI plans to delay the launch of its highly anticipated GPT store to early 2024. Custom GPTs and the accompanying store
was a major announcement at OpenAI’s DevDay conference, with the store expected to open last month.

November 2023

ChatGPTs mobile apps top 110M installs and nearly $30M in revenue

After launching for iOS and Androidin May and July, ChatGPT’s have topped 110 million combined installs and have reached nearly $30 million in consumer
spending, according to a market analysis by data.ai.

ChatGPT celebrates one-year anniversary

OpenAI hit a major milestone: one year of ChatGPT. What began as a “low-key research preview” evolved into a powerhouse that changed the AI industry forever.
</item 5>

<item 6>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
OpenAI’s GPT Store lets you build (and monetize) your own GPT

Users and developers will soon be able to make their own GPT, with no coding experience required. Anyone building their own GPT will also be able to list it on
OpenAI’s marketplace and monetize it in the future.

ChatGPT has 100 million weekly active users

After being released nearly a year ago, ChatGPT has 100 million weekly active users. OpenAI CEO Sam Altman also revealed that over two million developers use
the platform, including more than 92% of Fortune 500 companies.

OpenAI launches DALL-E 3 API, new text-to-speech models

DALL-E 3, OpenAI’s text-to-image model, is now available via an API after first coming to ChatGPT-4 and Bing Chat. OpenAI’s newly released text-to-speech API,
Audio API, offers six preset voices to choose from and two generative AI model variants.
</item 6>

<item 7>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
Beyond GPT-4 and OpenAI DevDay announcements, OpenAI recently connected ChatGPT to the internet for all users. And with the integration of DALL-E 3, users are
also able to generate both text prompts and images right in ChatGPT.

Here’s a timeline of ChatGPT product updates and releases, starting with the latest, which we’ve been updating throughout the year. And if you have any other
questions, check out our ChatGPT FAQ here.

Timeline of the most recent ChatGPT updates

December 2023

OpenAI re-opens ChatGPT Plus subscriptions

After pausing ChatGPT Plus subscriptions in November due to a “surge of usage,” OpenAI CEO Sam Altman announced they have once again enabled sign-ups. The Plus
subscription includes access to GPT-4 and GPT-4 Turbo.

we have re-enabled chatgpt plus subscriptions! 🎄 thanks for your patience while we found more gpus.
</item 7>

<item 8>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
Should we automate away all the jobs, including the fulfilling ones? Should we develop nonhuman minds that might eventually outnumber, outsmart, obsolete and
replace us? Should we risk loss of control of our civilization? Such decisions must not be delegated to unelected tech leaders. Powerful AI systems should be
developed only once we are confident that their effects will be positive and their risks will be manageable.

OpenAI connects ChatGPT to the internet

OpenAI launched plugins for ChatGPT, extending the bot’s functionality by granting it access to third-party knowledge sources and databases, including the web.
Available in alpha to ChatGPT users and developers on the waitlist, OpenAI says that it’ll initially prioritize a small number of developers and subscribers to
its premium ChatGPT Plus plan before rolling out larger-scale and API access.

OpenAI launches GPT-4, available through ChatGPT Plus

GPT-4 is a powerful image- and text-understanding AI model from OpenAI.
</item 8>

<item 9>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
A person can also specify their family size, so the text-generating AI can give responses about meals, grocery and vacation planning accordingly.

The FTC is reportedly investigating OpenAI

The FTC is reportedly in at least the exploratory phase of investigation over whether OpenAI’s flagship ChatGPT conversational AI made “false, misleading,
disparaging or harmful” statements about people.

TechCrunch Reporter Devin Coldewey reports:

This kind of investigation doesn’t just appear out of thin air — the FTC doesn’t look around and say “That looks suspicious.” Generally a lawsuit or formal
complaint is brought to their attention and the practices described by it imply that regulations are being ignored. For example, a person may sue a supplement
company because the pills made them sick, and the FTC will launch an investigation on the back of that because there’s evidence the company lied about the side
effects.

OpenAI announced the general availability of GPT-4

Starting July 6, all existing OpenAI developers “with a history of successful payments” can access GPT-4.
</item 9>

<item 10>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
Released March 14, GPT-4 is available for paying ChatGPT Plus users and through a public API. Developers can sign up on a waitlist to access the API.

ChatGPT is available in Azure OpenAI service

ChatGPT is generally available through the Azure OpenAI Service, Microsoft’s fully managed, corporate-focused offering. Customers, who must already be
“Microsoft managed customers and partners,” can apply here for special access.

OpenAI launches an API for ChatGPT

OpenAI makes another move toward monetization by launching a paid API for ChatGPT. Instacart, Snap (Snapchat’s parent company) and Quizlet are among its initial
customers.

February 2023

Microsoft launches the new Bing, with ChatGPT built in

At a press event in Redmond, Washington, Microsoft announced its long-rumored integration of OpenAI’s GPT-4 model into Bing, providing a ChatGPT-like experience
within the search engine.
</item 10>
=== END ITEM id=cc8620d2c3846428 ===
