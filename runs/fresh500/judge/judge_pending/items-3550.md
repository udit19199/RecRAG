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

This file has 1 items.

=== ITEM id=f25aee6b6fcf64bb ===
Gold sentences and facts:
Sentence 0: Plus, you need to make sure the Alexa app is always open and running in the background.
  Fact 0.0: Users need to make sure the Alexa app is always open and running in the background.
Sentence 1: Amazon’s Echo devices will now allow kids to have interactive conversations with an AI-powered Alexa via a new feature called “Explore with Alexa.” First announced in September, the addition to the Amazon Kids+ content subscription allows children to have kid-friendly conversations with Alexa, powered by generative AI, but in a protected fashion designed to ensure the experience remains safe and appropriate.
  Fact 1.0: Amazon's Echo devices will now allow kids to have interactive conversations with an AI-powered Alexa via a new feature called 'Explore with Alexa'.
  Fact 1.1: Explore with Alexa was first announced in September.
  Fact 1.2: Explore with Alexa is an addition to the Amazon Kids+ content subscription.
  Fact 1.3: Explore with Alexa allows children to have kid-friendly conversations with Alexa.
  Fact 1.4: Conversations in Explore with Alexa are powered by generative AI.
  Fact 1.5: Explore with Alexa is designed to be protected, to ensure the experience remains safe and appropriate.

Retrieved items:
<item 1>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
I’ll talk about machine learning and then generative AI. I think that Amazon has been at the forefront of machine learning for decades now. As you can imagine,
early on with Jeff [Bezos], if you needed to predict where inventory needed to go, one person couldn’t do that. We’ve involved machine learning as part of that,
from the get-go. AWS has the Machine Learning Toolkit. Now that involves generative AI, and there’s over 100,000 businesses that are using that toolset today.
We’re seeing where it’s going. We have what we call Codewhisperer that will help us in our actual coding of the robotic systems.

Real language?

Exactly right. If you’re trying to do this procedure or routine, it suggests you can write your subroutine this way. Cut and paste it. Very straightforward,
very easy. It helps with the overall productivity. In robotics, generative AI has a lot of promise.
</item 1>

<item 2>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
To my surprise, it feels less gimmicky than I expected. But despite Apple’s efforts, it doesn’t take long to run into double tap’s limitations.

Double tap makes using the Smart Stack more intuitive, but I wish it could scroll AND select. GIF by Amelia Holowaty Krales / The Verge

Media controls are a good example. Should a double tap either pause or play your music? Or should it let you skip to the next track? If you’re someone who uses
your smartwatch to control playback on smart speakers, the former makes more sense. If you’re a runner and the wrong song pops up on your playlist, the latter
is more useful. I’ve run into this in various scenarios, but this happens to be one of only two instances where you can choose what double tap does. (For me,
I’ve set double tap to skip to the next track.)

That lack of choice is also apparent in third-party apps.
</item 2>

<item 3>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
It is aiming to help any software play nice with ChatGPT and other LLM ecosystems.

What big eyes you have: Adobe continues to push for easier image editing, showing off its Project Stardust as a sneak preview of its next-gen AI photo editing
engine.

Holding back the tide: Creatives across industries are strategizing in a campaign that targets potential corporate abuse of AI technology. The conglomeration is
realistic about the ways that musicians and some other creatives could benefit on an individual level from automating parts of their work. The goal is that AI
tools “become ways for individual humans to make more money, work less, and compete with the corporations that exploit them.”

Tech you can touch

A while back I argued that Apple’s new AR headset is a game-changer for startups. It seems that’s likely the case at the high end. But more in the realm of
affordability, Meta Quest 3 takes a step closer to mainstream AR/VR, Brian reports.
</item 3>

<item 4>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
There’s a scene where Eggsy takes a call through the glasses during an important dinner. To everyone else, he looked like a dapper gent with some snazzy frames
about to eat some fancy food. But because of his glasses, Eggsy was able to hear (and see) things they couldn’t. My experience wasn’t exactly the same. (I had
no imminent bombs to defuse.) But the point is I spent a lot of time wearing these in public doing and listening to things that people looking straight at me
weren’t aware of. It doesn’t get more incognito than that.

That comes with pros and cons. I’ll get to privacy in a bit, but if you’re worried about looking like a total jabroni, like this pic of me wearing the Bose
Frames Tempo, fear not.

In the name of content creation

I have my priorities straight. As soon as I unboxed and paired these glasses, the first thing I did was take a photo and a video of my cats Petey and Pablo.
</item 4>

<item 5>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
But is that distinction really enough to make a difference?

The double tap algorithm has to be able to sort through a lot of noisy data to detect when you are — and aren’t — making the gesture. GIF by Amelia Holowaty
Krales / The Verge

Yes, according to David Clark, senior director of Apple Watch software engineering. “Because we’re on a purpose-built part of the processor, we’re not
contending with all the other things the CPU is doing at any given time,” says Clark. The result is the Series 9 and Ultra 2 are 15 percent more accurate at
detecting the double tap gesture, and the feature itself is much less power intensive.

I wouldn’t blame anyone for feeling skeptical. But there is an absurd amount of data that needs to be processed for double tap to work. At the most basic level,
the algorithm that detects the double tap gesture is trained on data from the accelerometer, gyroscope, and optical heart rate sensor collected from the wrist.
</item 5>

<item 6>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The offers include the Echo Dot back at an all-time low of $23, the Echo Dot with Clock for $35 (a $25 discount), the standard Echo within $5 of its all-time
low at $55, the larger Echo Studio for $155 and the entry-level Echo Pop back at its Prime Day price of $18.

Of those, the Echo Dot and base Echo are likely your best bets — the former is the "best under $50" recommendation in our smart speaker buying guide, while the
latter is our "best under $100" pick. The Echo Studio is still decent if you want better audio quality, though it's harder to recommend when the Sonos Era 100
is also on sale, while the Echo Pop is essentially a weaker-sounding Echo Dot for only a few bucks less. But if you're building a smart home around Alexa, each
device offers similar functionality.

Amazon Echo Show Black Friday sale

Along those lines, most of Amazon's Echo Show smart displays are also discounted.
</item 6>

<item 7>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
(Though, I found myself reaching for the volume rocker on my phone far more often. Habits are hard to break, especially if you often have your phone in hand
anyway.) On the right side, there are two action buttons that you can use to take or decline calls, put the device into pairing mode, or mute Alexa. If you
press the back action button twice, you can launch a personalized playlist on the music streaming service of your choice. For me, I’d think that’d be a list
full of K-pop and sad indie artists like Phoebe Bridgers and Mitski. Instead, the glasses played a list full of artists I didn’t know and songs that I would
never listen to.

Like I said, these are more headphones than smart glasses.

Alexa on your face

The main thing that’s supposed to set the Echo Frames apart is the fact that they have Alexa built in. My problem here is that Alexa has never been and still
isn’t a particularly good voice assistant when you’re on the go.
</item 7>

<item 8>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
(Spoiler alert: Yes.)

Rumors are swilling that OpenAI may be considering developing its own AI chips. That’s going to get interesting, especially if you’ll recall that Nvidia’s
ongoing stock market rally is likely driven by the current boom in AI. The company’s ChatGPT’s mobile app hit a record $4.6 million in revenue last month, but
growth is slowing. Oh, and there’s no need to shed tears for Nvidia quite yet; Brian’s piece breaking down how Nvidia became a major player in robotics is super
interesting.

Adobe has doubled down on its Firefly generative AI models. This week, Frederic covered how the software can now generate more realistic images and can help
artists create vector graphics in Illustrator. Neato.

More on the AI front

If AI can’t go to the mountain, the mountain will come to AI: Dutch startup Tidalflow exits stealth with backing from Google’s Gradient Ventures. It is aiming
to help any software play nice with ChatGPT and other LLM ecosystems.
</item 8>

<item 9>
Amazon’s iRobot purchase sucks up formal competition concerns in EU (TechCrunch, 2023-11-27T23:29:10+00:00)
At the time the EU’s then competition chief, Margrethe Vestager, trumpeted the outcome as setting what she dubbed “new rules for how Amazon operates its
business in Europe” — arguing the settlement meant the ecommerce giant could “no longer abuse its dual role” as marketplace operator and own brand retailer; and
further claiming the outcome would ensure “competing independent retailers and carriers as well as consumers will benefit from these changes opening up new
opportunities and choice.”

Given the commitments the EU already extracted from Amazon after those earlier investigations it’s interesting to see the bloc remains concerned over levers the
ecommerce behemoth still has its disposal to potentially influence competitive outcomes on its marketplace vis-à-vis iRobot vs rival robot vacs.

Since then Amazon has also been named a gatekeeper under the EU’s shiny new ex ante competition regulation, the Digital Markets Act — which lists its
marketplace as a core platform service. This designation means Amazon must comply with a series of up-front obligations, which include restrictions on self
preferencing.
</item 9>

<item 10>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
On a loud train, I couldn’t even hear it despite turning the volume up to the max.

This isn’t a problem limited to the Echo Frames — it’s a common problem with any open-ear audio headphones. That said, the same song on the Meta smart glasses
sounded a bit richer. These were a lot better for podcasts or less bass-heavy songs, but you still can’t get away from the feeling like you’re listening to
something from a few feet away instead of right next to your ear.

I don’t love the charging stand, but battery life has been improved.

At the same time, there’s a fair amount of audio leakage. No one asked me to turn things down while I was commuting. Trains and city noises are loud. But at the
same volume in the office, all of my co-workers could hear that I was listening to something. They might not have been able to discern the song, but it was loud
enough to be distracting.

As for call quality, these were good enough.
</item 10>

<item 11>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
Just don’t expect much in the way of deep sub-bass response.

Other Prime Day wireless headphone deals

Amazon Echo Buds (2023)

Amazon Echo Buds (2023) $35 $50 Save $15 See at Amazon

Prime members can get the latest Amazon Echo Buds for $35, which is $15 off and an all-time low. This is another pick in our guide to the best budget wireless
earbuds. Specifically, the Echo Buds should appeal to those who prefer a more open design, one that lets in outside noise but doesn’t insert directly into your
ear canal. They can sound solid for the price with a bit of EQ tweaking, and they support features we don’t often see for less than $50, such as wear detection
and multipoint connectivity. They also have Alexa baked in, natch.
</item 11>

<item 12>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
For starters, the Alexa Kids science team narrowed down the new experience, which leverages Alexa’s LLM (large language model) technology, to include only
kid-friendly fun facts and trivia questions. Initially, the content will come from just two partners, the World Wildlife Fund and A-Z animals. In time, the team
would like to expand the AI to include other areas of interest to kids, like space, music, video games and sports.

In addition, and perhaps most importantly, the generative AI experience is not happening in real time on the device.

“We want to go slow and be intentional and be measured with how we’re introducing this new tech, as well as any new tech for kids, which is why we’re not just
hooking the experience up to an LLM at runtime and kind of letting kids go at it,” explains Arjun Venkataswamy, senior product manager for Alexa Kids, in an
interview with TechCrunch.
</item 12>

<item 13>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
Amazon has worked with local and national governing bodies to ensure the same day delivery service complies. In a lot of ways, this is a bit of a brave new
world, and there are bound to be some stumbles on the way to a potential future where delivery drones from companies like Amazon and Alphabet’s Wing are a
common sight in the skies above our heads.

One thing Amazon has going for it on the pharmacy front is the fact that it doesn’t trade in narcotics, meaning that opioids won’t be flying over anyone’s
heads. Also, the company is going to start rolling out the new MK30 drone, which it claims is significantly quieter than the last model. Again, this is an
important thing if we’re planning to have these things buzzing around the skies.

Also worth pointing out is the arrival of the brand-new first-party system, Sequoia. The company notes:

Sequoia allows us to identify and store inventory we receive at our fulfillment centers up to 75% faster than we can today.
</item 13>

<item 14>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
As for call quality, these were good enough. I called a friend during an hour-long walk, and she was able to hear me despite beeping trucks and wind. In her
words, I sounded “echo-y,” and she could hear a lot of the ambient noise around me, but at no point was she unable to hear me. I do like that you can pair the
glasses to multiple devices and have them switch between the two — that’s something the Ray-Ban Meta Smart Glasses weren’t really capable of. However, this is
only useful if you’re getting clear glasses, as you shouldn’t be wearing sunglasses indoors while on your laptop.

The right side has two action buttons. The volume rocker is on the left side. You can also see some of the directional speakers and mics.

The controls are at least easy to navigate. On the left arm, you’ve got a self-explanatory volume rocker. (Though, I found myself reaching for the volume rocker
on my phone far more often.
</item 14>

<item 15>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
Style is one of the most underrated criteria for smart glasses, and put simply, you’re just not going to wear something that makes you look like a dweeb.
Everyone’s face and vision is different, and a successful pair of smart glasses is going to account for that by offering a wide range of styles, colors, and
fits.

It’s a vibe.

With the third-gen Echo Frames, you can choose between clear, prescription, blue light filtering, and sunglass lenses. They also come in multiple shapes,
including round, cat eye, square, rectangle, and “modern” rectangle. These start at $269.99 for the most basic clear lenses, $299.99 for blue light filtering
lenses, and $329.99 for sunglasses.

These are all subtler options, but if you like a flashier style, Amazon is also continuing its partnership with Carrera. That extra pizzazz comes with a heftier
price tag. The Cruiser (the one I have) and Sprinter model will both set you back $389.99.
</item 15>

<item 16>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
They lack noise cancellation but feature a lightweight, open-ear design that should feel more comfortable.

The second-gen Amazon Echo Buds are on sale at Amazon and Best Buy with the wired charging case for $64.99 ($54 off). The same Echo Buds with a wireless
charging case is $85.99 (also $55 off) at Amazon. Meanwhile, you can purchase the third-generation Echo Buds for $34.99 ($15 off) from Amazon, which matches
their all-time low price.

Amazon Echo Buds (third-generation, 2023) $ 35 $ 50 30 % off $ 35 $ 35 $ 50 30 % off Amazon’s newest Echo Buds lack ANC but feature a semi-open design that
should make it easier to remain aware of your surroundings. They also integrate with Alexa and support multipoint pairing. $35 at Amazon
</item 16>

<item 17>
X plans to use payment, phone and ID verification to stop bots, in addition to the new $1/yr fee (TechCrunch, 2023-10-18T17:33:48+00:00)
A report this week from market intelligence firm Similarweb, for example, found that X’s web traffic and monthly active users on mobile had declined
post-acquisition.

Users today have far more options for microblogging and public discourse, thanks to products from Twitter-like startups and tech companies such as Spill,
Bluesky, Pebble, Countersocial, Spoutible, Hive and the open source platform Mastodon, as well as efforts from tech giants, like Meta’s new app Threads. Few of
the other social apps currently charge a fee, unless it’s for premium features, like some of the third-party Mastodon apps do.

In addition to presenting friction at sign-up, other critics have argued a fee could exclude genuine users and increase the digital divide.
</item 17>

<item 18>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
It relies on your phone for a connection, and that’s a pro and a con. So long as you have a stable Bluetooth connection and your phone has signal, you can use
Alexa reliably while on the go. On the flip side, you don’t have much offline usability on that front. Plus, you need to make sure the Alexa app is always open
and running in the background.

It says to just ask Alexa, but I didn’t find much to ask beyond the weather and timers.

Even so, it’s just weird to say “Alexa” in public. (You can change the wake word to Echo if that feels better, but for me, it did not.) This is an issue I have
with nearly every pair of smart glasses with some kind of voice assistant. Earbuds are a visual and cultural signal that we all implicitly understand. If I’m
talking to midair with AirPods in, you can be confident I’m on a call.
</item 18>

<item 19>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
There’s no camera, no screen, and nothing to clue anyone in that you’re not just wearing ordinary glasses.

6 Verge Score Amazon Echo Frames Carrera Cruiser $ 314.99 The Good More stylish and more options

Improved battery life and audio

Can use with multiple devices The Bad Bass still isn’t great and audio leaks

Does less or sounds not as good as others in this category

Alexa still isn’t the best assistant when you’re on the go

Pricey for the category $315 at Amazon How we rate and review products

Amazon isn’t straying too far from that formula with these third-gen Echo Frames. The big thing now is that they’re lighter, the battery lasts longer, the bass
is more bassy, and they look a lot more stylish than previous iterations. I don’t think that’s enough to turn the Echo Frames into a must-have gadget — but it’s
a half-step in the right direction.

Strike a pose

It’s a big deal that Amazon’s latest Echo Frames look nicer than before.
</item 19>

<item 20>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
27, includes both a ton of deals carried over from Black Friday plus some new ones.

We're curating a running list of Amazon's best Cyber Weekend deals, spotlighting some of our favorites and noting when good deals inevitably sell out. Read on
for the full rundown, and check back often: We're going to be updating this story incessantly as the sale continues, as well as our even bigger (if you can
imagine) list of Cyber Monday deals across more retailers.

Note: All newly added deals are marked with a ✨, while deals with a 🔥 have dropped to an all-time low price. Amazon's invite-only deals for Prime members are
marked with a 📨. Deals with a strikeout were either sold out or expired at the time of writing.

Echo, Fire TV, and Kindle deals

Why we like it

An Echo Show is a subtle yet game-changing addition to any room — and for less than $40 with this rollover Black Friday to Cyber Monday deal, there's little
reason to not make your life easier.
</item 20>

<item 21>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
There are speakers and microphones in the left-hand arm as well. This tiny toggle in the hinge also cuts Bluetooth and the camera if you don’t need it.

Calls are another story. These glasses trump the majority of smart glasses I’ve tested. I’ve taken a few calls from my spouse while on the go in loud
environments. I had no trouble hearing them, and they had zero issues hearing me (provided I had good cell service). That’s likely because there are now five
mics, one of which is in the nose pad. It made me sound clear in all my videos — almost like I was the main character in a first-person video game.

Tapping once on the right side starts or pauses your audio. Sliding forward or back controls volume. Tapping twice opens up Spotify favorites.

The lenses you pick can impact whether you want to use these as headphone alternatives. Because Meta sent me a pair of sunglasses, it was tough to see how well
these would fare in my usual workday.
</item 21>

<item 22>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The recently updated Echo Show 8, for one, is on sale for a new low of $105, while the smaller 5.5-inch Echo Show 5 is back down to an all-time low of $40.
Those two typically retail for $150 and $70, respectively. Again, both devices come bundled with a free LED smart bulb. You can also get an Echo Show 5 with a
Ring Video Doorbell for $65.

The Echo Show 8 is the top Alexa pick in our guide to the best smart displays; compared to the Echo Show 5, it packs a better screen, richer speakers and a much
sharper camera for video calls. But if you want something closer to a smart alarm clock for your nightstand, the smaller display still delivers most of the same
Alexa smarts. If you want a larger panel, the rotating 10.1-inch Echo Show 10 is $90 off at $160 as well.
</item 22>

<item 23>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
But they can’t. Instead, they’re corralled into Meta’s services. It makes sense — Big Tech loves protecting its walled gardens — but from a broader adoption
perspective, this is silly. It’s one of the reasons Snap’s Spectacles never took off. Meta’s mostly lucky that Instagram is still popular with influencers.

Previous Next









1 / 6 Petey seconds before deciding to run amok. Previous Next









1 / 6 Petey seconds before deciding to run amok.

It’s also easy to import photos and videos from the glasses to your phone, even if you’re on the go. The glasses have their own local Wi-Fi network, and your
phone just needs to connect to it with the Meta View app open. It can be a little slow if you have a lot of footage, but even then, it’s not too bad. For
example, yesterday, I imported 143 videos and photos.
</item 23>

<item 24>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
The latter is more of a boxy, Wayfarer-esque frame and gives you the option of sunglass or blue light filtering lenses.

I have a low nose bridge, so I had to keep pushing these up after a few seconds.

Because the Cruiser only comes with sunglass lenses, I wore these during my commute and on outdoor walks. They are a vibe. I’ve been described as channeling
Yeezy, a Kardashian reject, a card-carrying member of the Jersey Shore mafia, and a time traveler from the ’80s. I most definitely have turned heads while on
the street. I had fun wearing these, and most folks could pull this off so long as they put a little swagger in their step — but personally, this isn’t the
style I’d pick for my day-to-day sunnies, mostly because they didn’t fit my face well. While these are made of a lightweight acetate weighing 46.3g, I have a
low nose bridge, and these were slipping down my face every five seconds.
</item 24>

<item 25>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
While you can send normal texts, most of my contacts aren’t on Messenger or WhatsApp, and these don’t natively share to non-Meta apps. I imagine this will be
more useful to you if these are apps you use frequently.

There are five mics total, including one in the nose pad that is surprisingly good at making sure you sound clear on calls.

While AI features on the glasses are in beta, I can’t say that I was ever itching to use a ChatGPT-esque bot in the ways Meta suggested (i.e., writing raps and
poems, generating excuses to get out of parties, etc.) However, down the road, audio AI bots could be a useful form of augmented reality. The first version of
the Bose Frames tried to make audio augmented reality apps a thing but crashed and burned when third-party developers didn’t glom onto the idea. Meta’s approach
is a bit different. In a future feature drop, you’ll be able to ask the AI to identify objects in your surroundings via the camera.
</item 25>

<item 26>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
Those get you the option of transition lenses, too, though the third-gen Echo Frames are at least on a similar playing field when it comes to style. Likewise,
the Bose Frames Tempo and Soprano have a retail price of $249 — and can be found on sale for around $200. Those have similar battery life and better sound
quality.

Audio definitely leaks on these in quieter spaces.

These make some small moves in the right direction. Again, improving the range of available styles was a much-needed change. It’s good to beef up the audio, but
it wasn’t enough of a change to make these stand above the competition or a compelling alternative to wireless earbuds. But perhaps most crucially, I wasn’t
convinced to use Alexa more than I otherwise would have. As it stands, I think Amazon’s getting there with form. It’s just not quite there with function.
</item 26>

<item 27>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
Me talking to myself with no phone or AirPods in sight got me some odd looks from strangers — and confused looks from some of my friends.

In terms of notifications, I like that you have some control over when you get notified. There’s a VIP Filter you can curate so that only select apps and
contacts will notify you. The glasses will play a sound whenever you get a notification, and then you can pull your phone out to check. It won’t read your
texts, but I appreciate that. I don’t love it when Siri takes 10 years to read out the URL to a funny link my friends send me, for instance. It does mean you
have to be ruthless when setting up your VIP list, however.

You can set a VIP Filter to curate your notifications, but it’s best to be ruthless here since you only hear a ping.

For testing purposes, I did try issuing a few Alexa commands while I had these at home. I was pleasantly surprised that it didn’t trip up any of my Echo
speakers.
</item 27>

<item 28>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
The other thing I didn’t love about the Cruiser glasses was the build quality. While they look high fashion, they feel plasticky in my hands and not befitting
of their nearly $400 price tag.

Forget the bass

As I said, these are less smart glasses than they are a pair of open-ear headphones. On that front, the Echo Frames are alright for the category but are nothing
mind-blowing.

Bass is purportedly three times better on the new Echo Frames, but they’re still not going to bring the thump of even standard AirPods. I’ve been listening to a
lot of Stray Kids lately, and Felix’s TikTok-breaking rumbly baritone is absolutely lost on these. In God’s Menu, the song’s famous “cookin’ like a chef I’m a
5-star Michelin” line is reduced to zero-star Michelin. On a loud train, I couldn’t even hear it despite turning the volume up to the max.
</item 28>

<item 29>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon has a bunch of private-label clearance on sale for up to 55 percent off. Want D-cell batteries for $5? Here you go. How about compostable plates for $8?
Giant crayons for $9? A truly hideous fanny pack for $12? The point is, there are 10 pages full of random items to choose from, and all of them are cheap. Go
wild.

Photograph: Amazon

Other Echo Show devices are also on sale, but the Echo Show 8 is our favorite. This product comes with a free trial of Alexa Together, an Amazon service that
aims to replicate the tasks of a caregiver. It usually costs $20 per month. Set a reminder to cancel it if you aren't interested in subsequent charges.

The Echo Studio is the best-sounding Alexa speaker, but it's also pretty expensive. This price matches a low we've seen just once before. It has more powerful
sound in general, but the changes are especially noticeable on the low end.
</item 29>

<item 30>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
Amazon made a number of announcements on the robotics front this year. At the top of the list was a pair of news items revolving around the Prime Air service.
Starting this year, customers in College Station, Texas, will be able to get medications from Amazon Pharmacy delivered via drone.

Next year, the service will launch in a third U.S. city, as well as yet-to-be-named spots in the U.K. and Germany. The service had its share of ups and downs
over the years (so to speak), including layoffs in 2020 and company-wide job cuts earlier this year. Amazon is, understandably, approaching the project with
baby steps. It’s currently limited to one city in Texas and another in California.

Aside from difficulties scaling, there’s also a whole bunch of regulation to contend with. Amazon has worked with local and national governing bodies to ensure
the same day delivery service complies.
</item 30>

<item 31>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
It took me a hot second to figure out that you’re supposed to place them on the stand vertically so that the lenses are pointed straight up at the ceiling. The
way the stand is designed, I’d expected you’d plop them in horizontally. I missed the charging case of Meta’s smart glasses, which killed two birds with one
stone and was a much more elegant charging solution overall.

Pay more for less

If you’re a heavy Alexa user, I can see paying the $270 for the base model and maybe using FSA or HSA funds if you need prescription lenses. But while I like
the look of the Carrera Cruiser model, this is not nearly $400 worth of tech and style, especially not when the Ray-Ban Meta Smart Glasses start at $299 — a
mere $30 more than the cheapest Echo Frames. Those get you better build quality, a surprisingly good hands-free camera for photos and video, the ability to
livestream to Instagram, better audio quality, and a much better mic.
</item 31>

<item 32>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
That means the Alexa app will include a list of the questions asked by kids in the household (those with a kids’ profile) and the response Alexa provided. That
history can be stored or deleted either manually or automatically, depending on your settings.

Alongside the launch of “Explore with Alexa,” the new Echo Pop Kids speakers will also now be available for purchase, starting at $49.99 in the U.S.

The Echo Pop Kids will come in two new designs: Marvel’s Avengers and Disney Princess, which feature corresponding character themes. Kids can use the devices to
hear a greeting, fun fact or joke about an Avenger or Disney Princess, in keeping with the theme. Both also include six months of access to the Amazon Kids+
subscription service, which, in addition to “Explore with Alexa,” also offers a range of kid-friendly games, apps, books, videos and more, including custom
Alexa themes.

However, you don’t need a specific “Kids” device to use “Explore with Alexa.”
</item 32>

<item 33>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
This means we can list items for sale on Amazon.com more quickly, benefiting both sellers and customers. When orders are placed, Sequoia also reduces the time
it takes to process an order through a fulfillment center by up to 25%, which improves our shipping predictability and increases the number of goods we can
offer for Same-Day or Next-Day shipping. Obviously this is all a matter of reducing delivery times — also the driving factor in the company’s Prime Air
investments. The company has already set next- and same-day delivery expectations in many areas, so one wonders when we arrive at the point where any additional
time savings becomes effectively negligible. I suspect if you were to put the question to Amazon, they would say “never.”

I didn’t get to that specific question during my time with Amazon Robotics chief technologist, Tye Brady. Instead, our conversation primarily focused on three
important (I think) topics. The first is the company’s pilots with Agility’s Digit systems.
</item 33>

<item 34>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
$130 at Amazon

Smart speakers and displays

Echo smart speaker (fourth-gen) $ 55 $ 100 45 % off $ 55 $ 55 $ 100 45 % off The best Amazon Alexa smart speaker, thanks to its excellent sound, nice design,
and built-in smart home hub, the Echo (fourth-gen) is a great way to get started with the smart home. Along with being a smart speaker it’s also a Matter
controller, Thread border router, and Zigbee bridge, so it can connect all your gadgets to your smart home. $55 at Amazon

Smart lighting, locks, and more

TP-Link Tapo L930-5 smart light strip $ 35 $ 50 30 % off $ 35 $ 35 $ 50 30 % off A great price for a great smart light strip that works with every smart home
platform including Apple Home.
</item 34>

<item 35>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
This would also allow kids to enter the more conversational Q&A experience.

Plus, over the next few months, Alexa will also prompt kids on some occasions, asking if they want to hear something interesting about animals.

Unlike more traditional conversations with Alexa, the AI experience works two ways. That is, it’s not just kids asking Alexa a question and receiving a
response.

“One of the things we think is really cool about this paradigm is kids aren’t just asking Alexa questions and getting the answers — Alexa is now asking kids
questions,” says Venkataswamy. That is, Alexa could ask the kids a trivia question like “What’s the fastest animal on Earth?”

As any teacher will tell you, by having the kids try to think of the answer first, the answer will stick in their minds better when they hear the response.

“Right now it’s, it’s narrow. Alexa is asking kids trivia questions,” Venkataswamy continues. “But we want to continue expanding on that and making it more
interactive.”
</item 35>

<item 36>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
“What our AI is doing is taking trusted content and then figuring out what’s fun, looking at what’s fun, turning them into a trivia question — so it is doing
useful things for us at scale that we wouldn’t have been able to do without this tooling…but we feel really good about the safety guardrails that are in place
right now in terms of content,” says Venkataswamy.

To access the new experience, kids can trigger the AI-generated facts or trivia in one of two ways. They can either utter a particular phrase that kicks off
“Explore with Alexa,” like “Alexa, let’s explore animals” or “Alexa, tell me an animal fact.” But the more interesting way to use this feature is to have kids
engage in organic conversations with Alexa where this topic could come up. For instance, a kid might ask “What does a lion’s roar sound like?” or “How fast can
a cheetah run?” This would also allow kids to enter the more conversational Q&A experience.
</item 36>

<item 37>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Not Sonos fast there: Audio company Sonos scored a big $32.5 million win against Google a while back. Now it transpires that the company’s patents were deemed
unenforceable and invalid. Whoops. A federal judge threw out the $32.5 million win this week.

When it clicks, it really clicks: We took a deep look at Pixel 8, and our team discovered that it delivers solid performance and design upgrades. The camera got
a particularly enthusiastic shout-out, with Darrell declaring that Google’s Pixel 8 Pro camera is the new mobile photography champ, and Brian waxing lyrical
about the phone’s picture-snapper in “The camera’s still the thing.”

Who needs computers anyway?: It seems like all our mobile devices may be starting to cannibalize sales of personal computers — Ron reports that PC shipments
decline slows in Q3 2023 and that Apple’s sales plunge over 23%.

Let’s get together

Reddit’s API-powered chaos continues, but it appears that things are starting to resolve a little.
</item 37>

<item 38>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
It’s fine at answering odd queries, setting timers, and telling you the weather — but it’s much better at controlling your smart home than replacing Siri or
Assistant.

It’s not that you can’t do things. You can now use this to make non-Alexa calls and, if you have an Android phone, reply to text messages. Directions are also
possible, but it’s clunky. Alexa told me I’d get a notification on my phone to start... but that meant tweaking my notification settings to a less preferred
option. When I did get it working, it suggested I go to Bowling Green in Kentucky instead of the Manhattan train station five minutes away. Most things are
still just easier (and faster) on my phone. As a result, I didn’t have a lot of reasons to actually use Alexa on these glasses. That was only exacerbated by the
fact that I had a pair of sunglasses instead of regular glasses.

It relies on your phone for a connection, and that’s a pro and a con.
</item 38>

<item 39>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
The purpose of the Amazon Echo Frames is obvious: to provide quick access to Alexa no matter where you are because it’s on your face. But generally speaking,
that’s not why anyone wants smart glasses, let alone a pair that costs $389.99 like the Carrera Cruiser model I’ve been wearing for the past week.

For better or worse, most people’s vision of smart glasses is informed by Tony Stark, James Bond, and other iconic sci-fi and spy movie characters: sleek,
discreet devices that have some sort of hidden mixed reality display or the ability to capture the world around you. The original Google Glass cemented that
image, while successors like the Snap Spectacles and the Ray-Ban Meta Smart Glasses have leaned heavily into content creation. But the Echo Frames hasn’t really
ever been quite that ambitious. Like the Bose Frames, Amazon’s approach to smart glasses has primarily been as a pair of open-ear headphones that you can take
calls on, listen to music with, and ask the occasional Alexa query.
</item 39>

<item 40>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
However, you don’t need a specific “Kids” device to use “Explore with Alexa.” The feature works on any device set to kids mode or any communal family device, if
parents have set up their kids’ voice ID.

Initially, “Explore with Alexa” will be available in English only but internationalization is further down the road.

It’s harder for Amazon to estimate when such an AI feature will become available at runtime for kids, though.

“I can’t give you a timeline, because we don’t have a concrete answer for what exactly we’re going to be doing yet, although we do have plans and experiments
we’re planning to look into,” Venkataswamy says. “I will say that in terms of our criteria for when we’re going to get there, we’re working closely with the
Family Trust team at Amazon that’s connected to a variety of research institutions in the U.S…we want to be able to get some confidence from external partners
that our approach is right,” he adds.
</item 40>

<item 41>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
Amazon’s Echo devices will now allow kids to have interactive conversations with an AI-powered Alexa via a new feature called “Explore with Alexa.” First
announced in September, the addition to the Amazon Kids+ content subscription allows children to have kid-friendly conversations with Alexa, powered by
generative AI, but in a protected fashion designed to ensure the experience remains safe and appropriate.

Though there are already some AI experiences that cater to younger users, like the AI chatbots from Character.ai and other companies, including Meta, Amazon is
among the first to specifically look to generative AI to develop a conversational experience for kids under the age of 13.

That also comes with constraints, however, as generative AI can be led astray or “hallucinate” answers, while kids could ask inappropriate questions. To address
these potential problems, Amazon has put guardrails into place around its use of gen AI for kids.
</item 41>

<item 42>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
“Reliability also means that when you’re doing things that are almost like a tap, or a double tap, that we’re not erroneously triggering the gesture.”

“Reliability means that when you do the gesture, we’re able to detect it,” Clark says. “Reliability also means that when you’re doing things that are almost
like a tap, or a double tap, that we’re not erroneously triggering the gesture. We got to make sure we’re able to detect the right thing through by tuning these
things with the right scenarios.”

Meaning, the algorithm also has to be able to differentiate when someone is in motion, the type of activities they’re doing, and what other features they may be
using on the watch at a given point in time. Streaming music or taking calls might seem unrelated to double tap, but the algorithm must be able to account for
the noise introduced by subsystems like LTE and Bluetooth. That’s harder to do well when everything is done on the main CPU.
</item 42>

<item 43>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
“The way that we’ve integrated an LLM here is we use it to generate content at scale offline, and then go through a review process that includes both humans, as
well as AI, and then take that reviewed content and then put it into our experience,” he says.

In other words, kids aren’t using generative AI on the fly when conversing with Alexa, and the content is pre-reviewed and comes from a small dataset of just
animal facts and sources.

However, because the AI can generate tens of thousands of potential responses, not every answer can be reviewed by a human before being added to the experience.
To that end, Amazon is also using AI to help it review the materials it’s using for “Explore with Alexa.”
</item 43>

<item 44>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
When I replayed it, I could hear her trolling me from behind. Is it something you’ll make use of often? Probably not, but it’s fun nevertheless.

But is it really smart?

Not really. At least, not in the way you’ve probably envisioned smart glasses from sci-fi movies.

For example, the Meta AI and voice assistant? It’s nothing like Peter Parker issuing commands to EDITH via the smart aviators he got from Tony Stark in
Spider-Man: Far From Home. While the Meta assistant sounds very natural, it can’t do a whole lot of stuff yet, and it takes a hot second to process commands.
The most I used it for was taking photos and videos hands-free, listening to texts as they came in, as well as sending messages. But even here, the Meta
assistant got tripped up because my spouse apparently has multiple entries in my contact list.
</item 44>

<item 45>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
(This is both for the case itself when it’s empty and for the glasses when they’re in there.) Charging is quick, too. The other day, I went from 15 percent
battery after three hours of heavy use to 100 percent in less than an hour. I’ve also had these for a whole week, and aside from the initial charge, I haven’t
had to plug in the case whatsoever. You do end up charging the frames multiple times a day because where else are you going to put them when they’re not in use
if not the case?

Headphone replacement?

The nice thing about these glasses is you don’t have to use the camera at all. They’re also a viable replacement for your headphones. Unlike the camera, the
audio features works like any other Bluetooth headset in terms of what apps you can use, though there is one built-in Spotify integration you can enable.

You control the audio with a gesture control area on the right arm, just under the capture button.
</item 45>

<item 46>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
The smart screen responds to Alexa commands that are particularly handy when your hands are full, like asking for measurement conversions mid-cooking, checking
the weather mid-rushing out the door, or turning off your smart lights with a sleeping kid in hand. Plus, it's got a 5.5-inch screen and better sound than its
predecessor, making it perfect for watching videos or video calling friends and family.

More Amazon device and service deals

Amazon services

Audible Premium Plus — $5.95/month $14.95/month for four months (save $9/month; new customers only; get an additional $20 Audible credit)

Echo Buds

Echo smart displays

Echo smart speakers

Fire tablets

Fire TVs

Note: All Fire TVs come with a free 6-month subscription to MGM+ (a $35.94 value).
</item 46>

<item 47>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
The first is the company’s pilots with Agility’s Digit systems. I wrote about this a couple of times last week, including a piece titled “Humanoid robots face a
major test with Amazon’s Digit pilots” that went up over the weekend.

I do genuinely believe there are going to be a lot of eyes on this thing. It’s not that I think it’s the end of Agility if Amazon opts not to extend a contract.
It’s more that if Amazon decides to pursue it further, it’s going to cause a lot more companies to take bipedal/humanoid robots a lot more seriously. I’ve been
saying the whole time that I’m holding off on judging the efficacy of humanoids until we see more in the field, and Amazon clearly feels the same way.

The company operates at such an unfathomable scale (have you visited a regional fulfillment center lately?), that it truly needs to feel absolutely confident
before it begins implementing new technologies into its workflows.
</item 47>

<item 48>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
I was pleasantly surprised that it didn’t trip up any of my Echo speakers. There is a feature where you can ask any Echo speaker you have to locate your Frames.
That’s nice, but at the same time, I doubt it’s something most people will frequently use. As a lifelong glasses wearer, mine are always either in a case or on
my nightstand because. I have a specific drawer for sunglasses. Plus, this feature relies on your glasses having a decent charge.

Speaking of charge, these held up well over the past week. My commute is around 60–80 minutes, depending how much the MTA wants to test me. I’ve gotten about
five hours of media playback and calls thus far and have about 30 percent battery left. Meanwhile, a roughly 50-minute call drained the battery about 20
percent. Charging from zero to 100 percent takes about 2.5 hours, though I’m not a big fan of the charging stand’s design.
</item 48>

<item 49>
Amazon’s iRobot purchase sucks up formal competition concerns in EU (TechCrunch, 2023-11-27T23:29:10+00:00)
Today’s announcement by the EU, following several months of in-depth examination looking at how the transaction might impact competition, lays out formal
concerns for Amazon to respond to. The EU’s objections focus on foreclosure risks.

The EU says its concerns focus on whether the deal will give Amazon the ability and incentive to foreclose iRobot’s rivals by deploying strategies aimed at
preventing competitors from selling RVCs on Amazon’s marketplace and/or making it harder for them to do so — such as by delisting rival products; reducing their
visibility in both non-paid (i.e. organic) and paid results (i.e. ads) displayed on its marketplace; limiting their access to certain widgets it operates (such
as the “other products you may like” feature) or “certain commercially-attractive product labels” (e.g. ‘Amazon’s choice’ or ‘Works With Alexa’); and/or by
directly or indirectly raising the costs of iRobot’s rivals to advertise and sell their RVCs on its marketplace.
</item 49>

<item 50>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
“But we want to continue expanding on that and making it more interactive.”

Eventually, Amazon wants to have this generative AI experience integrated at runtime for both kids and adults, but it knows it needs to proceed carefully,
especially with the former.

“We do want to integrate an LLM in runtime in a more protected way than we would integrate it for adults…However, this approach lets us iterate and figure out
the right ways to get both safe and delightful content outputted from the LLM for kids,” says Venkataswamy.

Amazon is also preparing to launch an AI-powered “Let’s Chat” Alexa experience for adults later this year, he says.

In terms of privacy, the company notes it’s not training its LLM on kids’ answers. In addition, the “Explore with Alexa” experience and any future LLM-backed
features will continue to follow the same data handling policies of “classic Alexa” (non-AI Alexa).
</item 50>
=== END ITEM id=f25aee6b6fcf64bb ===
