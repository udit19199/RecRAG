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

=== ITEM id=052cff55897aafa4 ===
Gold sentences and facts:
Sentence 0: Halloween isn’t the only holiday on the horizon now that October is drawing to a close.
  Fact 0.0: Halloween is not the only holiday on the horizon.
  Fact 0.1: October is drawing to a close.
Sentence 1: If you’re in the midst of a new relationship this holiday season, you may be faced with the opportunity to introduce your significant other to your family.
  Fact 1.0: The reader may be in a new relationship this holiday season.
  Fact 1.1: The reader may be faced with the opportunity to introduce their significant other to their family this holiday season.

Retrieved items:
<item 1>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

We’ve all been there. A friend’s wedding is three days away and you don’t have anything to wear. The last thing you want to do is drag yourself around
high-street shops, so inevitably you turn to ASOS. After all, the company is known for its next day delivery and easy returns service.
</item 1>

<item 2>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
And it’s depressing to think that my mum is in so few of our family photos because she was always the person on the other side of the camera.

A decent Bluetooth-enabled tripod can resolve these issues. I’ve had good experiences using Atumtek’s 60-inch Self-Stick Tripod — it features a discreet,
detachable Bluetooth shutter remote that you can pair with your smartphone, sparing you from having to set a timer and run like hell. Simply get into position
and use the remote to snap as many shots as you need to ensure it’s caught you at a flattering angle. It also extends up to 60 inches to squeeze everyone into a
group selfie if you’re using it as a selfie stick. This could be a brilliant gift for any “Instagram boyfriends” who spend hours of their vacations as their
partner’s dedicated paparazzi.
</item 2>

<item 3>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 3>

<item 4>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
Beauty tech deals

Drone deals

Camera deals

GoPro

Lego deals

Gift card deals
</item 4>

<item 5>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
That’s nice, but glassholes are going to use this device however they please. The rest of us have to figure out how to not be a glasshole on the fly.

For example, these glasses are perfect for an outdoor wedding. I just so happened to be invited to one this past weekend. But while it’s normal to take photos
and record wedding footage on your phone, would that apply to content taken on smart glasses? It felt wrong to make any unilateral decision, so I asked my
friend for permission.

Would you notice this privacy LED light? Because it means I’m recording.

While it was weird to explain, she gave me her blessing. I got to protect my eyes from the sun, discreetly record the ceremony for the couple, keep my phone in
my bag, and stay present in the moment. Afterward, my friend was happy to have that footage since there wasn’t a videographer. At the same time, you won’t find
those photos or videos in this review because this was a private ceremony.
</item 5>

<item 6>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
I’ve had my Slice Micro for a few months, so I’m not worried about it dulling yet, but it is unclear if the blade is replaceable.

Headphone hanger

Kaitlin Hatton, audience manager

Anchor Pro under-desk headphone hanger $ 12 $ 15 20 % off $ 12 $ 12 $ 15 20 % off An under-desk dual headphone hanger that uses 3M adhesive for mounting and an
included Velcro strap to anchor a headphone cable. $12 at Amazon

I gave this a try for one of our TikTok videos, and it has not disappointed me yet. I use it to hold my Razer Kraken headset and some extra cords. It’s small
enough to remain out of the way but large enough to hold more than the headset itself. It has a pretty strong hold and doesn’t give, even as I raise my standing
desk up and down several times a day.
</item 6>

<item 7>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
They can use it to buy whatever they need for the kitchen, as well as to take online cooking classes where live instructors help students make everything from
chicken piccata to tiramisu. Classes start at $29 per household, with each taking between 90 and 120 minutes a pop. For those with a sweet tooth, Goldbelly’s
monthly ice cream subscription allows them to enjoy up to six pints of ice cream or 24 ice cream sandwiches a month, all of which are sourced from small
creameries all over the country. It’s a pricey subscription, however, with a three-month plan going for an eye-watering $299.85.

allows them to enjoy up to six pints of ice cream or 24 ice cream sandwiches a month, all of which are sourced from small creameries all over the country. It’s
a pricey subscription, however, with a three-month plan going for an eye-watering $299.85.
</item 7>

<item 8>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
No? Well, it doesn’t matter. The important part is you can actually buy a five-song EP on vinyl of Spidey’s real-life holiday album, one that features songs
from Shameik Moore, Chris Pine, and Jake Johnson. Yes, there’s even that Xmas classic, “Spidey-Bells.”

Price: $19.99+ Merchbar Discogs Marketplace

Pokémon Carry Case Playset Backpacks for children are universally cute, sure, but each and every one of them would be infinitely cooler if they opened into a
pokémon playset. This plastic backpack does just that, unfolding to reveal a collapsible climbing wall, a sparring platform, and other arid environments for
small two-inch plastic pokémon to play or battle in.

Price: $33.99+ Walmart Target Macy’s

Hurry Up Chicken Butt The best children’s games are the ones that get them learning or doing something positive without even realizing it.
</item 8>

<item 9>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
(Or, “That’s pretty cheap, but maybe I’ll wait until the price goes down some more...”)

So here are some of our staff’s most-liked gear and gadgets, much of which is still discounted from Cyber Monday.

Tech tools

Electronics repair kit

Alex Cranz, managing editor

Tekton Everybit Tech Rescue Kit $ 22 $ 29 24 % off $ 22 $ 22 $ 29 24 % off A 46-piece screwdriver kit that can help you repair practically any tech device out
there. $22 at Amazon

I own at least two of these little Tekton Everybit Tech Rescue Kits, and I frequently buy them for friends and family, too. For an average price of $35, you get
a screwdriver with nearly every bit you’d need for most gadgets (including the weird ones for Apple products), a plastic and a metal spudger, tweezers, and a
suction cup. I’ve replaced batteries in iPhones with this kit.
</item 9>

<item 10>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
Between being a mom and a new grad with a salary to match, Plauché says she can barely manage her daily expenses. Still, she feels a responsibility to give her
family gifts because that’s how they have traditionally shown each other love.

“I don’t want to give my family this message that they’re not loved and it definitely adds a lot of pressure,” she said.

Johnson feels guilty because the holidays are the time she feels she can show her family how grateful she is for them. She has always prided herself on being a
great gift giver who not only finds something nice but knows how to spot unique and special gifts.

“I think I’m a little embarrassed to tell them that this year I might not be able to be a good gift giver,” said Johnson.

Acknowledging that you’re feeling pressure is a good first step towards making a plan to set expectations and be realistic about what you can spend.
</item 10>

<item 11>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Americans started preparing their Thanksgiving menus weeks ago, with the requisite turkeys and stuffing ingredients likely already purchased for the holiday,
which is celebrated this year on Thursday 23 November.

Apart from the food - arguably the main component of the day - the holiday is a beloved time of year when Americans come together to celebrate what they are
thankful for, either with family or friends.

In America, Thanksgiving is a cultural holiday that symbolises peace, thankfulness, and the beginning of the holiday season.

What is Thanksgiving and where did it come from?
</item 11>

<item 12>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
“Sometimes it can be helpful for them to know about the dynamics that they’re stepping into and how they can best support you. Frankly, they should be aware if
there is tension or if there is stress within your family.”

(Getty Images)

Communication before the holidays goes both ways, and there are things that your family should know about your significant other too. “If there’s something
about your partner that could be surprising to your family, or that’s a notable difference from who someone you’ve brought home before, tell your relatives
that,” Zar said. “Let’s set your family and partner up for success.”

Before bringing your significant other home for the holidays, you may want to express to your family how you wish for them to feel included - such as
incorporating your partner’s family traditions into your own celebration. However, Zar advised against oversharing information before Christmas. You still want
your family and partner to connect in person, rather than hearing about each other through the grapevine.
</item 12>

<item 13>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
While the winter holidays are still weeks away, you could use your Friendsgiving to host your annual gift exchanges.

For example, many friend groups in the US have opted for the budget-friendly activity of Secret Santa, where each person is randomly assigned someone to give a
gift to. During the exchange, you then reveal to your pal that you’re their “secret Santa,” before giving them their present.
</item 13>

<item 14>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Granted, it’s bulkier than buying one or two specialized adapter plugs, but if you’ve got a multi-continent itinerary, it’s a game-changer. What I like about
this one from Epicka is that it comes with a spare fuse in case things go sideways with voltage.

The only caveat is that, although it says “universal,” it’s technically only the four most common types of plugs. That’ll get you by in most countries, but it’s
not a guarantee in places like Brazil, South Africa, or India. Even so, I’ll take this over price gouging at airport electronics shops or having to take time
out of my schedule to visit a local hardware store.

Lovely lights

Brandon Widder, senior commerce editor

I’m a big fan of ambient lighting, even when I’m 50 miles from the nearest outlet.
</item 14>

<item 15>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
and onto your wall. Just grab a level to make sure you put them on straight!

The Google Nest Hub Max has a nice big screen and slim, powerful speakers to match. It's our favorite smart display for a variety of reasons, from how nicely it
doubles as a photo frame to how great it is as a kitchen assistant.

Best Prime Day Home, Apparel, and Personal Care Deals

Therabody Smart Goggles Photograph: Therabody

Therabody's Smart Goggles (9/10, WIRED Recommends) use heat, vibrations, and light pressure to massage your eyes and temples. The app lets you customize
sessions and track your heart rate to help reduce stress and anxiety. It feels amazing, but it's very expensive—all Therabody products are—and I noticed a small
hole in the eye pad after a while. It hasn't gotten bigger, but it's worth noting. We're testing Gravity's competing eye massager right now.
</item 15>

<item 16>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
So when fellow video extraordinaire Vjeran Pavic (The Verge’s supervising producer) recently surprised me with a very cute birthday note and this magical little
gadget, I was elated.

And if that wasn’t enough, it has a carabiner hook. It is everything I have ever wanted in a rubber case and more. To have both my SD card reader and all my
cards in one place is priceless (well, actually $39.95). Thank you, Vjeran. <3

A mobile tripod for holiday snaps

Jess Weatherbed, news writer

When you go on holiday with your partner or family, you generally get stuck with three options when it comes to taking group photographs: a cramped selfie,
leaving someone out to take the picture, or asking a total stranger to take it for you. Not to be dramatic or anything, but I’d rather not ruin my vacation by
trying to figure out which individuals nearby are the least likely to dip the minute I hand over my phone.
</item 16>

<item 17>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
More headphone and earbud deals

Headphones

Earbuds

Tablet deals

Gaming deals

Gaming headsets

Mashable Deals Want more hand-picked deals in your inbox? Sign up for Mashable's daily Deals newsletter. Loading... Sign Me Up By signing up you agree to our
Terms of Use and Privacy Policy Thanks for signing up!

Gaming mice

Gaming keyboards

VR headsets

Meta Quest 2 — $249 $299.99 (save $50.99) + free $50 Amazon credit with code META50 🔥

Speaker deals

Vacuum deals

Cordless vacuums

Robot vacuums and vacuum/mop hybrids

Kitchen deals

Pizza ovens

Sparkling water makers

Toaster ovens

Smart home deals

Note: Echo devices are listed above under "Amazon device and service deals."

Blink

Chromecast

Google Nest

Fitness deals

Smartwatches and fitness trackers

Note: Apple Watches are listed above under "Apple deals."
</item 17>

<item 18>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The recently updated Echo Show 8, for one, is on sale for a new low of $105, while the smaller 5.5-inch Echo Show 5 is back down to an all-time low of $40.
Those two typically retail for $150 and $70, respectively. Again, both devices come bundled with a free LED smart bulb. You can also get an Echo Show 5 with a
Ring Video Doorbell for $65.

The Echo Show 8 is the top Alexa pick in our guide to the best smart displays; compared to the Echo Show 5, it packs a better screen, richer speakers and a much
sharper camera for video calls. But if you want something closer to a smart alarm clock for your nightstand, the smaller display still delivers most of the same
Alexa smarts. If you want a larger panel, the rotating 10.1-inch Echo Show 10 is $90 off at $160 as well.
</item 18>

<item 19>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $10+ Amazon We’re Not Really Strangers Toys R Us

Kit Adam mechanical keyboard Building a mechanical keyboard is a hobby oft-enjoyed by nerdy adults, but what if you could build one with Legos? The Kit Adam by
KBDcraft is just that: a hot-swappable 60 percent board with a case constructed of Lego-style bricks. Not only does that make it simple and fun to build
together but it also makes it infinitely customizable with your pieces.

Price: $99.99 KBDcraft

BuddyPhones Cosmos Plus Headphones built for kids are low key some of the best gadgets parents can own. They come in handy while doing homework and can go a
long way in keeping things a little less hectic during screen time, especially in the car. The noise-canceling BuddyPhones Cosmos Plus feature both wireless and
wired connectivity, an included case, shareable audio, and — most importantly — a volume limiter to protect young ears.

Price: $79.90+ Amazon Walmart BuddyPhones

The Super Mario Bros.
</item 19>

<item 20>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
BUDGET

Alev is a big proponent of the 50-30-20 budgeting method, where 50% of your income is allocated for necessities like food and rent, 30% for things you want, and
20% for savings and debt repayment.

To find space in your budget for gifts, Alev recommends that you plan ahead as much as possible and only take money from the 30% portion of your budget.

If the 50-30-20 is not the right format for you, there are plenty of other budgeting methods that you can use. Whether is recording your spending on an Excel
spreadsheet, using an app or writing it down on a notebook, keeping a budget is most effective when you do it in a format that works for you.

If you are looking for a budget template, Microsoft Office offers a holiday spending-focused version.
</item 20>

<item 21>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Adobe Analytics’ figures are based, it says, on 1 trillion visits to U.S. retail sites, 100 million SKUs and 18 product categories. Salesforce says it taps data
from 1.5 billion consumers in its research. (Both companies work with a number of giant and smaller retailers, so they have the infrastructure to provide this
kind of intel to these customers on an ongoing basis.)

Breaking out some of the trends in how people are shopping:

— Overall, desktop sales are still exceeding other kinds of screens when it comes to conversions and number of items purchased, but mobile is the standout
device in the evening hours, when it accounted for a whopping 59% of all online sales (likely because people were using that time to socialize and buy on the
sly).
</item 21>

<item 22>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
It was the first time anyone building in modern tech put together a practical, straightforward, all-encompassing guide for conceiving, building, shipping, and
marketing web apps. Jason and David’s words are efficient when they need to be, detailed when it matters, and packed full of nuance that’s both unique and
endearing. The book feels like it started as an internal series of posts or a handbook to help scale 37signals beyond the core team (from what I remember,
Basecamp launched in 2004 and had quickly found success). Whatever the format, what lends “Getting Real” authenticity is the fact that 37signals used these
exact techniques to ship Basecamp and find its customer base. To this day, I’ve never read anything like it. It’s one of those books that you can finish in an
afternoon but stays with you for far longer, morphing into a reference book for the times when you need some extra perspective.
</item 22>

<item 23>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
The Santa bribe turns the focus of Christmas into "selfish gain on the part of your children," Keeley added.

"Love your kids enough to learn how to manage their behavior appropriately and teach them self-discipline."

"It’s also lazy parenting, which never pays off in the long run," she said. "Being a mom is a professional career and deserves to be treated accordingly."

She added, "Love your kids enough to learn how to manage their behavior appropriately and teach them self-discipline."

3. Becoming a ‘holiday martyr’

It’s important to keep the holidays well-rounded, Keeley said.

5 HOLIDAY DECORATING MISTAKES THAT COULD REDUCE YOUR CHEER THIS YEAR

She called out "martyr moms" who are at their "peak performance" during Christmastime, putting everyone else before themselves.

"They wear themselves out making sure everyone else has the perfect Christmas, but never put themselves on the receiving end," she said.
</item 23>

<item 24>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

If you’re in the midst of a new relationship this holiday season, you may be faced with the opportunity to introduce your significant other to your family.
However, it’s likely you’ve found yourself mulling over an array of reasons why the holidays may not be the right time for such an introduction.

The holiday season is often perceived as the most wonderful time of year, but that’s not necessarily the case for everyone.
</item 24>

<item 25>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We're testing Gravity's competing eye massager right now. It's not app-controlled, but it's much cheaper and we don't hate it so far.

The TheraFace Pro is a very expensive self-care tool. We liked it, finding it exfoliated away blackheads, cleared up stuffy sinuses from allergies, and even
minimized fine lines. But there are also buzzwordy functions that may or may not work, like microcurrent. It hasn't gone on sale often in its yearish shelf life
so if you can afford to spend this much on a skincare device, it's a good time to grab it. Unfortunately, the hot and cold heads are an additional $99.

Willow Go Wearable Breast Pump Photograph: Willow

Our favorite wearable breast pump is easy to use, easy to clean, and easy to bring anywhere. What's not easy is the price tag you usually find on the Willow Go
(8/10, WIRED Recommends).
</item 25>

<item 26>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
However, it likely won’t be the last opportunity for you to save. As someone who’s been covering deals for The Verge and Polygon for years, I’m shocked by how
often I see these low prices, often spoken of as if they’re a flash in the pan, extending through much of December. That said, it’s more likely that price cuts
on products you want can go by unnoticed unless you’re tracking deals yourself.

Track deals yourself

We love to tell you about great deals. But there’s a limit to the kind of products that we write about, and the ones that we see. If you’re not comfortable
leaving it up to the chance that we’re going to tell you about price cuts on the products you really want, you have the power to track deals with relative ease.

If you only shop on Amazon, CamelCamelCamel remains one of the best tools for tracking price changes and history for products.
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
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
On Equity this week, the crew talked about the SBF trial; deals from VR firms Rainforest, At One Ventures, Section 32 and Greylock, where venture funding has
declined; and how Fearless Fund, a firm founded to invest in women of color, is being barred from awarding grants to Black women founders.

Meanwhile, Found featured Esther Rodriguez-Villegas from Acurable, a medical device company that makes patient-friendly wearable devices to diagnose and manage
respiratory conditions at home. As a career-long academic, Rodriguez-Villegas talks about how she never intended to be a founder until she learned about how the
currently available medical devices make it extremely difficult to detect and treat diseases like sleep apnea and epilepsy.

And over on Chain Reaction, Jacquelyn did a crossover episode with Alex about the SBF trial.
</item 28>

<item 29>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Now add in the cuteness factor of this Animal Crossing-inspired design, which comes with a digital copy of New Horizons, and there’s not much topping this
kid-friendly console.

Price: $199.99 Target

Skullcandy Jib True 2 With the 3.5mm headphone jack quickly going extinct — thanks, Apple — wireless headphones have become the main mode of listening to music.
If you’re anxious about giving your children a pricey pair of earbuds, however, Skullcandy’s Jib True 2 are here to save your budget. The inexpensive pair sound
just fine, and they have built-in Tile tracking so you can find them should your kid misplace them.

Price: $28.17+ Amazon Best Buy Walmart

Amazmic Kids Karaoke Microphone If you were a ’90s kid, you might remember those terrible echo mics.
</item 29>

<item 30>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Give yourself an excuse to celebrate

(The White Company)

Christmas isn’t just about the Big Day, but finding an excuse to celebrate everything, from an impromptu evening of drinks or a family get-together playing
games. And as such celebrations are better with tasty treats to hand, The White Company has a range of homeware that makes sure you’re always ready for the
occasion whenever food or drink are called for. We love these Ferne Twisted Stem Champagne Coupes with their hand-twisted stems twinkling under the festive
lights and the hand-blown glass providing an extra touch of class to whatever sparkling drinks you serve in them.

For handing round the drinks, canapés or snacks to your guests we recommend this Barton Serving Tray. Its warm, silver-tone finish has wintery good looks,
setting off whatever you’re serving in style, while the high-quality aluminium, crafted in India, is durable enough to survive parties or energetic family play.
</item 30>

<item 31>
Thanksgiving 2023: What stores will be open on the holiday? (The Independent - Life and Style, 2023-11-06T10:40:17+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

On Thursday 23 November, Americans will be hard at work to prepare their Thanksgiving dinner, with foods on the menus ranging from a roasted turkey to a green
bean casserole.

Aside from the dishes served in the lavish feast, which can vary based on families’ cultures and traditions, Thanksgiving is also the annual holiday for people
to commemorate all that they’re grateful for.

In the midst of planning the big meal, there’s also a huge range of ingredients that need to be purchased at your local grocery store.
</item 31>

<item 32>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Black Friday and Cyber Monday may be in the past, but some sales are still hanging around (although maybe not for long). For more leftover deals we recommend
across all categories, be sure to check out the rest of the Cyber Monday still available here.

Every month or so, we like to ask our staff about their favorite stuff — whether it’s pet toys, travel aids, kitchen gadgets, or straightforward tech. And the
results are usually very different, very interesting, and a lot of fun.

In celebration of the annual post-Thanksgiving sales, we looked through some of our recent “favorites” articles and found deals on a lot of the tech, kitchen
tools, travel aids, and pet toys we like. We thought we’d list a few in case you’ve read about them in the past and thought, “Well, that sort of sounds good,
but it’s a bit pricey.”
</item 32>

<item 33>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $21+ Chatbooks

Parchie watches Giving a kid a watch once they’re able to tell time is a small acknowledgment that they’re starting to have some responsibility bestowed upon
them. While many watches aimed at children are cheesy, cheap garbage, these waterproof timepieces from Parchie are fun, adequately sized for smaller wrists, and
built to last without costing a small fortune.

Price: $55.25+ Amazon Parchie Hodinkee

Keith Haring Kids’ Chair What’s cooler than Keith Haring’s playful and uplifting artwork? Well, for one, having it be a decorative yet functional part of your
home. This kid-sized chair constructed of lacquered beech wood can add a touch of whimsy to any room and, frankly, would look absolutely adorable when pulled up
to a small desk for a little arts and crafts.
</item 33>

<item 34>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
I’ve replaced batteries in iPhones with this kit. I’ve built entire PCs with this kit. I’ve swapped out backplates on Steam Decks and housings of Joy-Con
controllers with one of these kits. I’ve even used it to repair my eyeglasses.

One of the best parts of the kit is it all goes in a single case that can be tossed in a computer bag or purse or be left in a desk drawer at the office. But
honestly, the main reason I love it is the selection and quality of the bits. Too often, precision screwdrivers have super soft bits that strip the first time
you use them with a screw that’s been tightened by a machine. Given that most gadgets have at least one too-tight screw, I’ve gone through quite a few cheap
screwdriver kits before I settled on this one. While I’m slowly building out a high-quality selection of precision screwdrivers, most people don’t have that
luxury or necessity.
</item 34>

<item 35>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
At the moment, Rosetta Stone is offering up to 50 percent off of its plans, with the 12-month tier for learning just one language starting at $126 ($42 off).
Finally, a gift card to a rideshare service like Uber (Amazon, Best Buy, Target) or Lyft (Amazon, Best Buy, Target) will come in handy when they need a ride to
the airport. It will also come in handy if their New Year’s Eve plans include popping a few celebratory shots.

Gifts for health and wellness fans

For health and wellness enthusiasts, many services offer a wealth of streamable fitness classes to help them get fit at home. Other gifts can help your giftee
practice self-care and lighten their load with meditation or even massages. Below, we’ve listed out a range of options that’ll help your giftee take care of
both their body and mind.
</item 35>

<item 36>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Universal travel adapter

Victoria Song, senior reviewer

Epicka universal travel adapter $ 20 $ 25 20 % off $ 20 $ 20 $ 25 20 % off Epicka’s universal travel adapter is an all-in-one adapter that includes four
different plugs that cover over 150 countries. $20 at Amazon

In my youth, I forgot to pack plug adapters for international trips one too many times. Buying them once you’ve landed in another country isn’t always easy,
either. And if you’re like me, your relatives in rural Korea don’t always have more than one plug for your American devices — in which case, you’ll have to
share with your six other cousins. Nope. Absolutely not. Which is why I never leave this country without a universal travel adapter.

Basically, it’s six plug adaptors in one. Depending on which one you get, it might come with USB ports so you can charge multiple devices in one outlet.
</item 36>

<item 37>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
In a recent poll from the American Psychological Association, 41 per cent of US adults said their stress levels increased from November to January when compared
to other months of the year. Nearly 50 per cent of Americans also described their stress level during the season as “moderate”.

Everyone has different concerns leading up to Christmas, Hanukkah, or New Years - from family drama at the dinner table to a small spats with your mother about
decorations. With what can be stressful events, it only begs the question: do you really want to bring your partner into the mix? While it’s important to
eventually introduce your loved ones to your significant other, relationship experts believe there are some discussions you should have beforehand, especially
during the holidays.

Speaking to The Independent, Rachel Zar - a licensed marriage and family therapist at Spark Chicago Therapy - acknowledged that while every family is different,
there’s a variety of problems that could arise during the holiday season - mainly because we put too much pressure on having a joyful holiday.
</item 37>

<item 38>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
It has a lot of potential in its ability, and you get to keep discovering features as it learns about your preferences.” – Rich

“I have recently gotten into the 60 Songs That Explain the ‘90s podcast. I am definitely not an early adopter here but am loving the deep dives on the songs
paired with just the right amount of sarcasm and history.” – Antek

“I’m pumped for the finale of Scavengers Reign! Really enjoyed the season with fantastic planet symbiotic flora, Aeon Flux adult animation / themes, and not
everyone is making it out alive.” – BG

“For over 15 years I have made a regular pilgrimage to Kriegs.net to check out the wallpaper that he puts out consistently by the start of the month. The design
is usually themed to the season and comes with the option of a calendar in the image. I don’t know if this is a widely known resource, but it has always felt
like a little secret that only I know about, which I am now willing to share.”
</item 38>

<item 39>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

In her forthcoming memoir, The Woman in Me, Britney Spears is expected to reflect on some of the most pivotal moments in her life, including her relationships.

Over the years, the pop star’s love life has continued to make headlines. Most recently, her ex-husband Sam Asghari filed for divorce after only 14 months of
marriage.
</item 39>

<item 40>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
Georgiana Laudi

Georgiana (Gia) Laudi helps SaaS businesses grow through her agency, Forget the Funnel. This is also the title of the book she co-wrote with her co-founder
Claire Suellentrop, and whose premise is to present readers with a “a customer-led approach for driving predictable, recurring revenue.”

Book recommendation: “Loved: How to Rethink Marketing for Tech Products,” by Martina Lauchengco

Product Marketing, particularly in tech, is one of the most foundational and yet also somehow wildly misunderstood disciplines. “Loved” by Martina Lauchengco is
exactly the comprehensive guide the startup scene so desperately needed. She manages to strike the perfect blend of accessible and comprehensive so that
everyone from founders to practitioners understand the critical role product marketing plays in successful companies and what good looks like at every stage of
growth.
</item 40>

<item 41>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
The Hue Bridge can be updated to support Matter. The ridiculously fun Yeelight Cube smart lamp is 40 percent off today, $54 at Amazon, with an on-page coupon.
You can also get $15 off additional cubes (regularly $60.99) to complete the modular RGB lamp. The Matter-compatible Cube lamp can double as a digital clock
face, ambient light, RGB color bonanza, or any variation of lighting fun using its interchangeable panel, dot matrix, or spotlight cubes.

Rachio Smart Sprinkler Controller $ 116 $ 150 23 % off $ 116 $ 116 $ 150 23 % off This smart sprinkler controller will stop your irrigation from running before,
during, or after a rainstorm, saving you money and the planet some resources. It’s at one of its lowest-ever prices right now and is super easy to install and
set up. $116 at Amazon

The Wi-Fi Kasa smart outdoor plug is a great option for automating your outdoor holiday lights.
</item 41>

<item 42>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Nevertheless, if you’re comfortable with these omissions, the first-gen model is still a good wearable to buy at this price.

Google Pixel Watch $ 200 $ 350 43 % off $ 200 $ 200 $ 350 43 % off Google’s first in-house smartwatch has a beautiful domed display and native Fitbit
integration for health tracking. The 41mm wearable comes with six months of Fitbit Premium and three months of YouTube Music. Verge readers can buy the wearable
at Wellbots for $199.99 when they use coupon code VERGEPIX80 at checkout. $200 at Wellbots

In case you missed it, you can still buy a couple of Blink security cameras and video doorbells for about half the price, which translates to some pretty good
deals on Blink Mini cameras and other gadgets.
</item 42>

<item 43>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
How to find the best Prime Big Deal Days deals?

WIRED is the only publication posting about Amazon Prime Day. Wait, sorry, looks a handful of other sites are, too. But you should only read WIRED, because we
actually vet every deal and compare it to the actual street price instead of an absurd MSRP that you will never observe in the wild. Also, we review the
products we recommend and don't just send you Prime Day deals on junk that will break. It's only a deal if you need it and it's good!

Are other retailers running sales?

Amazon Prime Day has inspired many imitators and you'll find sales from competitors like Best Buy, Target, and the like. Some of these sales are great, and
we'll flag when they are, but others are worth holding off on until Black Friday and Cyber Monday, when WIRED will again be the Internet's only website with
deals posts.

Retailer Sale Pages
</item 43>

<item 44>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

If there’s one thing we love here at Polygon, it’s the Halloween season.

We cover horror year-round, whether it’s the best horror movies you can stream at home or the best horror movies on Netflix, and generally, we have our finger
on the undead pulse of the newest and ghastliest releases in horror. We even have a list of the best horror movies of the year (ranked by scariness, of course).

Even still, Halloween is an especially spooky time of year, and it warrants special attention and celebration.
</item 44>

<item 45>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Yes, but its hydrating powers are well known. If you’ve got a skincare aficionado in your life, trust me, they’ll thank you.

is viral all over skincare TikTok and discounted to a mere $13.99. Is it a lil’ icky? Yes, but its hydrating powers are well known. If you’ve got a skincare
aficionado in your life, trust me, they’ll thank you. Hasbro’s Jenga: Super Mario Edition is selling for $14.99 ($7 off) at Amazon. The unique twist on the
classic block building game has you trying to scale the tower as Mario, Luigi, Peach, and Toad to defeat Bowser.

Verge merch Black Friday sale $ 21 $ 30 30 % off $ 21 $ 21 $ 30 30 % off Our merch store is running a Black Friday / Cyber Monday sale with 30 percent discounts
on all shirt designs, 40 percent off on mugs, and more.
</item 45>

<item 46>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
“I’ve mostly been trying to think of affordable gifts or combining gifts with my older sister,” said Johnson, a non-profit worker in Citrus Heights, California.

Plauché and Johnson are just two of the millions of people who had to start paying back student loans after the Biden administration ended the three-year
payment pause.

“We know that the holidays are often a very joyful time of the year and an expensive one every year,” said Courtney Alev, consumer financial advocate at Credit
Karma. “With federal student loan payments just resuming, it’s going to add another often very significant line item into holiday budgets.”

If student loan payments are cutting into what used to be your holiday budget, here are some recommendations:

THE PRESSURE IS REAL

From family expectations to social media and TV ads showing lavish gifts, many people feel that the only way they can show love is to spend a lot of money.
</item 46>

<item 47>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Love Letter is on sale at Amazon for $6.29 (around $9 off). The fairly simple card game for two to six players is easy to get into and acts as a great intro to
more elaborate tabletop games.

Govee 100ft Smart LED Strip Lights $ 15 $ 25 40 % off $ 15 $ 15 $ 25 40 % off Govee’s basic 100ft LED smart light strip comes with 64 preset scenes so you can
create different vibes based on your emotions, holidays, nature, and more. It also offers various music modes and connects to your phone via Bluetooth or the
Govee Home app. $15 at Amazon

Tekton Everybit Tech Rescue Kit $ 22 $ 29 24 % off $ 22 $ 22 $ 29 24 % off A 46-piece screwdriver kit that can help you repair practically any tech device out
there.
</item 47>

<item 48>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
These days, it feels like there’s a Starbucks pretty much everywhere you look now, meaning a Starbucks gift card (Amazon, Best Buy, or Target) can help your
giftee get their caffeine fix whenever, wherever.

gift card (Amazon, Best Buy, or Target) can help your giftee get their caffeine fix whenever, wherever. Sometimes, it’s better to leave the cooking to somebody
else. For foodies, a gift card to a food delivery service like DoorDash (Amazon, Target) means they can nab some crab rangoons from their favorite Chinese
restaurant without leaving home.

Gifts for music lovers

Whether your giftee is a musician or just loves to unwind with some music, there are a lot of digital presents you can buy. We all know about Spotify gift cards
(Amazon, Best Buy, or Target), but there are also other streaming services that you can gift as a subscription, some of which we’ve highlighted below.
</item 48>

<item 49>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Photograph: Technics

The Technics EAH-AZ80 (9/10, WIRED Recommends) are some of our favorite top-shelf earbuds thanks to their fantastic sound alongside great features and noise
canceling, and their ability to connect to up to three devices at once. This is one of the few sales we've seen all year, which makes their very high asking
price a lot more palatable.

Soundcore's Life Q30 are already impressive at full price thanks to noise canceling that punches well above its class, so this deal makes them something of a
steal. They add to the package with accessible and adjustable sound quality, good features, and great battery life.

Jump to a Topic: PC and Gaming Deals, Home and Kitchen Deals, TV Deals, Watch and Fitness Tracker Deals, Headphone and Earbud Deals, Smart Home Deals, Speaker
Deals

Smart Home Deals

Want to smarten up your home? See our guides to setting up your smart home, the best smart lighting, and the best mesh routers to get started.
</item 49>

<item 50>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$22 at Amazon

Logitech C270 HD $ 19 $ 40 53 % off $ 19 $ 19 $ 40 53 % off The C270 HD shoots in 720p resolution at 30 frames per second. It features a 55-degree field of
view, and it has a mono microphone. It’s nothing fancy, but it gets the job done. $19 at Amazon$22 at Target

LifeStraw personal water filter $ 10 $ 20 50 % off $ 10 $ 10 $ 20 50 % off LifeStraw’s basic filter removes unwanted viruses, bacteria, and microplastics as you
drink, giving you a safe way to hydrate no matter where you are. $10 at Amazon

The COSRX Snail Mucin Essence is viral all over skincare TikTok and discounted to a mere $13.99. Is it a lil’ icky? Yes, but its hydrating powers are well
known.
</item 50>

<item 51>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
“Exadelic” is different, and not just because it’s his first novel in over a decade: It is set in Silicon Valley, where a tech exec gets threatened by a rogue
AI.

Book recommendation: “The Steerswoman,” by Rosemary Kirstein

I love books which turn out to be far deeper, richer, and more thought-provoking than they originally seem, and the series of novels which begin with The
Steerswoman are my go-to example of just that. Read just the first few chapters, and you’ll think you “know” you’re reading a clichéd fantasy novel, albeit
better-written and more feminist than most; two adventurer women meet in a medieval-ish tavern, in a land plagued by dragons, and commence a quest to discover
the source of mysterious – some say magical – gems. You might be a bit surprised by the asides in which they begin to discuss math and physics, but still,
clearly a fairly forgettable genre fantasy story … right? …Wrong. Very, very wrong.
</item 51>

<item 52>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
The Nanoleaf Lines (8/10, WIRED Recommends) are great for subtle ambient light, but they can also sync to music or even mirror your screen to add immersion to
gaming. This is the cheapest we have seen the starter kit.

EufyCam 3 Photograph: Simon Hill

Capable of recording crisp footage at up to 4K with 16 GB of local storage on a connected home base (expandable to 16 TB), the EufyCam 3 (8/10, WIRED
Recommends) is a smart security camera system. Integrated solar panels top up the battery and onboard AI can detect people, pets, vehicles, and even learn to
recognize faces. It's a pricey system, and we stopped recommending Eufy cameras after a couple of security incidents but started testing again recently after
the company took steps to improve.

With an impressive feature list, this versatile camera will appear in our Best Outdoor Security Cameras in the next update.
</item 52>

<item 53>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
This multi-styling tool is also featured in our Best Hair Straighteners guide. It comes with round and paddle-brush attachments to get whatever look you're
trying to achieve. The price is a match of the lowest we have tracked.

Photograph: Amazon

WIRED readers love LifeStraw filters, and this is the lowest we tend to see them drop in price. We include this product in our guide to the Best Home Emergency
Gear. It removes 99 percent of waterborne bacteria and pathogens. At this price, you could pick one up for each member of the family.

This is very similar to a coat we recommended in our affordable cold-weather gear guide. Orolay coats consistently go viral because they're budget-friendly and
warm. While we haven't tested this exact jacket, the reviews are positive and the price is right. Other coats from the brand are also on sale.
</item 53>

<item 54>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
We suspect this Scent Stories Hamper will go down well with any recipient, with candles, hand wash, diffusers and more wrapped up in a hand-woven basket. The
scents of myrrh, fir tree and Nordic wood will have your lucky recipient breathing in the magic of Christmas through a swirl of seasonal aromas.

Enjoy the in-between days

(The White Company)

We all lose track of time over Christmas, not sure what day it is or questioning if it’s OK to eat mince pies and brandy butter for breakfast. But there’s still
plenty of time for fun and relaxation – a visit to see old friends, a quiet walk in the frosty woods and, of course, the fizz and sparkle of new year parties.

To help you get out of the house, even on the coldest mornings, this Down Filled Oversized Puffer Coat will keep you warm and help to make you look and feel
great, despite the excesses of Christmas.
</item 54>

<item 55>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
That’s where my vacuum sealer comes in.

While I can’t speak to the quality of other vacuum sealers, the FoodSaver I have is awesome. Not only does the thing help keep raw meat and other food fresher
for longer in the fridge, but it also helps save space in the freezer (each package of meat becomes much flatter when all the air is sucked out of it). With
this little machine, I can load up whatever I want in one of the FoodSaver bags, insert the open end into the machine, which vacuums up all the air and then
closes the bag using its heat sealing feature in one fell swoop. It’s pretty neat!

For the traveler

Carry-on backpack

Kaitlin Hatton, audience manager

Earlier this year, I committed to traveling more, and so I took a look at the gear I had that could be replaced after years of trekking the globe. My ratty old
secondhand carry-on bag was the first thing to be replaced.
</item 55>

<item 56>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
Read our review.

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

The best video doorbell deals

Blink’s Video Doorbell is half off at Best Buy right now, where you can grab it for just $29.99. The budget-friendly doorbell only features 1080p video, but it
offers all the basics, including motion-activated recording and alerts, night vision, and two-way audio.

The best smart security camera deals

Ring Floodlight Cam Wired Pro $ 200 $ 250 20 % off $ 200 $ 200 $ 250 20 % off The Ring Floodlight Cam Wired Pro delivers high-quality video with adjustable,
accurate motion detection, 2,000 lumens of light, and a good digital zoom. It offers smart alerts for people or motion and works with Ring or Alexa apps but not
any other smart home platform.
</item 56>

<item 57>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Plugs like these are a simple way to add some smart capabilities to any home, letting you turn on lights with just your voice, set automated schedules and
routines that are triggered by other activities. These would make a great stocking stuffer for anyone you know who's curious about smart home connectivity but
hasn't yet taken the plunge.

Xbox gift card

You can pick up a $50 Xbox gift card for $45 right now at Amazon and Target, a digital item that would make a good gift for a gamer who’s otherwise hard to shop
for. This card can be used on a number of things, including game downloads, in-game purchases, membership costs like Xbox Game Pass and more. If you or a loved
one is loyal to a different console, there are other digital gift cards on sale, too. A $70 PlayStation Plus gift card is going for $63 right now, while a
12-month Nintendo Switch Family plan is slightly discounted from $35 to $32.
</item 57>

<item 58>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Gifts for film and TV buffs

Regardless of whether you’re shopping for a movie buff or an avid sports fan, there are a number of subscriptions on the market that’ll grant your giftee access
to a wide range of content. Below are some of the most popular, as well as a few catered toward anime diehards, horror lovers, and those looking for something
more niche.

The Disney Bundle (monthly subscription, with ads) $ 15 The Disney Bundle caters to all kinds of passions as it grants ad-supported access to Disney Plus, Hulu,
and ESPN Plus for $14.99 a month. That way, sports fans can watch all the latest games, while the rest of the family streams Percy Jackson and the Olympians,
Ahsoka, and The Bear. $15 at Disney

Gifts for the gamers

If you’re not sure which type of games your giftee prefers, you can gift them an Xbox, PlayStation, or Nintendo subscription.
</item 58>

<item 59>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $79.90+ Amazon Walmart BuddyPhones

The Super Mario Bros. Movie – Van Playset It’s been a big year for Mario. Nintendo’s lovable Italian has a new movie and a new Nintendo Switch game in Super
Mario Bros. Wonder. If the tykes still can’t get enough of everyone’s favorite plumber, however, then the Super Mario Bros. Movie Van Playset may scratch that
itch — that is, until it’s time to rewatch the movie for the 100th time.

Price: $9.99+ Amazon Walmart GameStop

Kindle Kids (2022) The latest Kindle Kids offers young readers a sharp 6.2-inch display with adjustable front lighting, USB-C charging, and a battery that can
last for weeks on a single charge. The best part of Amazon’s kid-ified ebook reader, however, is that it’s ad-free and comes with a two-year warranty against
accidental damage, not to mention access to a ton of age-appropriate content.
</item 59>

<item 60>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
James Wise

You may know James Wise as a partner at VC firm Balderton Capital; but this London-based VC also wrote his first book, “Start-up Century: Why We’re All Becoming
Entrepreneurs – and How to Make It Work for Everyone.” Launched in the U.K. on November 23, it should make a great gift for aspiring entrepreneurs around you.

Book recommendation: “The Coming Wave: Technology, Power, and the 21st Century’s Greatest Dilemma,” by Mustafa Suleyman with Michael Bhaskar
</item 60>

<item 61>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It doesn’t have Matter or energy monitoring, but that’s alright at this price. $18 at Amazon (two-pack, with on-page coupon)

Amazon Smart Plug $ 15 $ 25 40 % off $ 15 $ 15 $ 25 40 % off Amazon’s apt-titled Smart Plug doesn’t require a hub and lets you add Alexa functionality to any
outlet, allowing you to control a range of devices with just your voice. $15 at Amazon$15 at Best Buy

Amazon Echo Glow $ 17 $ 30 43 % off $ 17 $ 17 $ 30 43 % off The Amazon Echo Glow is a multicolored smart lamp for children, one that can cycle through colors
and function as an Alexa-enabled sleep timer if needed. $17 at Amazon

TP-Link’s RE315 Wi-Fi extender is on sale for just $24.99 ($25 off), matching its best price to date.
</item 61>

<item 62>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
One of our great misfortunes today comes from not letting the carols of Christmas take their rightful place of importance.

Advertisers use them to sell products and so we miss their true meaning. A phone company's radio ad uses "Joy to the World" to hype a new phone plan.

AT CHRISTMAS, DON MCLEAN SINGS THE PRAISES OF ‘SILENT NIGHT,' OTHER HOLIDAY CLASSICS: ‘MY MOTHER’S FAVORITE'

Instead of "The Lord is come, let heaven and earth rejoice" — we now hear how much better one company's wireless plan is over another.

How can a hurting world know joy's powerful message of hope for a darkened world when marketing takes precedence over the words, "He rules the world with truth
and grace, No more let sin and sorrow grow ... He comes to make His blessings flow, far as the curse is found."

The most popular Christmas carol used in marketing ads is "Carol of the Bells."
</item 62>

<item 63>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
However, if you want to keep track of all the ghosties and ghoulies that’ll soon pay your front door a visit on Halloween, you can pick up the Blink Video
Doorbell with the latest Blink Outdoor security camera on Amazon for just $89.99 ($90 off).

Both of the 1080p cameras come with tech that’ll allow you to clearly see trick-or-treaters even after the sun goes down, in addition to support for motion
detection and two-way audio. The battery-powered Blink Outdoor 4 also covers a wider field of view and supports person detection, which wasn’t the case with the
prior model.

As budget picks, they lack some premium features, including smart alerts. You’ll also have to pay extra for features like cloud-based storage, though,
otherwise, they’re a pair of great security devices that’ll protect your home just fine for years to come.
</item 63>

<item 64>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
The inside has some dividers but nothing too complicated.

But what I probably like most about this fanny pack (and this brand in general) is how colorful their bags are. I got one in lavender, stuck some enamel pins on
it, and now there’s absolutely no mistaking this is mine. I can see it easily from a distance, which also makes it harder to lose. The mix between colorful
whimsy and practical functionality is something I wish I saw more often. All I’m saying is that two of my friends went out and bought the same bag in different
colors as soon as they saw me wearing it. And we’re all immensely happy with our purchases.

Products for your pet

Hair remover

Mitchell Clark, former news writer

ChomChom pet hair remover $ 25 $ 32 22 % off $ 25 $ 25 $ 32 22 % off The ChomChom is a reusable cat and dog hair remover that works great for furniture.
</item 64>

<item 65>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Prints and scans are good quality. It's also wireless and you can print from your phone too.

You've likely seen these candles floating around your feeds and they're great buys to treat yourself or to gift others. They're 13.5 ounces, smell good, and are
hand-poured in the US. Also astrology is fun, whether you're actually into it or not—according to the company, I, Nena, having been born on March 28, am
reclusive by nature. Accurate!

Photograph: Loop

I (Adrienne) have two pairs of these ear plugs, which are the Best for Sleep in our Best Earplugs guide. They are stylish, have different-sized ear tips, and
stay put much more easily than the foam ones that you buy in a giant can. I like that they're reusable!

This handy tool has been steadily $25 for the last few months. It isn't a huge discount, but if you have pets, you need this.
</item 65>

<item 66>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Other coats from the brand are also on sale.

A full review of this bed is coming, but the tl;dr is it's super comfy with a soft, machine-washable cover and it's big enough for adults to relax in. If you
stare longingly at your pet as they snooze in their tiny beds, you might want to consider investing in your own. It's expensive though, so the $100 discount is
welcome.

Photograph: Gravity

The Gravity Move (8/10, WIRED Recommends) is one of our favorite massage guns. It's compact but works sore muscles with ease. The Move comes with four
attachment heads, including a heated one that feels heavenly. We just wish the case was bigger—it only fits the device and one head at a time.

Navigating the sheer amount of printer options available is exhausting. We don't have a full printer guide just yet, but after my last one died, I bought this
one on the recommendation of a fellow WIRED reviewer and have been more than happy with the results.
</item 66>

<item 67>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
</item 67>

<item 68>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
(Amazon and Target) covers almost everything your giftee will need while on vacation. They can use it on a Southwest Airlines flight, buy gas from Chevron or
Texaco if they’re on a road trip, and even book an Airbnb or place a Grubhub order. For aspiring polyglots, a Rosetta Stone membership will make it easy to
learn everything from French to Arabic to Japanese from the comfort of their home. Along with lessons, memberships come with helpful extras, including speech
recognition tech to get the accent just right. At the moment, Rosetta Stone is offering up to 50 percent off of its plans, with the 12-month tier for learning
just one language starting at $126 ($42 off).

will make it easy to learn everything from French to Arabic to Japanese from the comfort of their home. Along with lessons, memberships come with helpful
extras, including speech recognition tech to get the accent just right.
</item 68>

<item 69>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Halloween isn’t the only holiday on the horizon now that October is drawing to a close. Once the clock strikes midnight on October 31st, Mariah Carey will
defrost, peppermint mochas will inevitably return, and the 2023 holiday season will have officially begun.

Thankfully for those looking to get in the festive spirit, Govee’s Matter-ready LED Strip Light M1 is on sale for an all-time low of $44.99 ($15 off) at Amazon
when you clip the on-page coupon. You can also buy it for $3 more direct from Govee through October 31st, which is still one of its better prices to date.

While handy throughout the year, Govee’s 6.56-foot (2m) light strip is particularly convenient during Halloween and other holidays. Not only can the bright,
tunable LEDs flash and blink to the beat of your music, but they can also act as a festive piece of decor that adds a pop of color to your holiday parties.
</item 69>

<item 70>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $8.95+ Amazon Mark-My-Time

Echo Dot Kids (fifth-gen) The animal-themed kids version of Amazon’s latest Echo Dot boasts all the same features as the regular model but comes equipped with a
selection of age-appropriate games. The Alexa speaker also comes with a one-year subscription to Amazon Kids Plus (which houses a large assortment of
audiobooks) and a two-year accident protection plan.

Price: $27.99 Amazon Best Buy Target

Shadows in the Forest Shadows in the Forest is a cute tabletop game you can play in the dark, a la flashlight tag. Anywhere from two to seven players can join
in on this asymmetrical game, which is easy enough to play for the whole family. One player uses the lantern to search for the other players’ Shadowling
characters, encouraging the group to work together.

Price: $31.99 Amazon Legacy Toys

A Very Spidey Christmas Remember that brief gag from Spider-Man: Into the Spider-Verse about Spider-Man having a Christmas album? No?
</item 70>

<item 71>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
These parents, said Keeley, "subconsciously compensate for a lack of self-worth and validate their role as a [parent] by creating too much busyness in their
life."

She said that "all that results from a mom who runs herself into the ground is just that: a mom who runs herself into the ground."

DELICIOUS CUT-OUT SUGAR COOKIES FOR CHRISTMAS: TRY THE SIMPLE RECIPE

She added, "If this is you, take a breath, put away the to-do list and ask yourself, ‘What would I have to believe in order to have a relaxed and joyful
Christmas?’ Maybe we can use that as a guide to sit back and relax."

4. Griping like the Grinch

Parents should be sure not to be "grinchy" around their kids amid holiday stress, Keeley said.

Children up to the age of 9 process information egocentrically, she said — which means if there’s a problem, they see themselves as the cause.
</item 71>

<item 72>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The offers include the Echo Dot back at an all-time low of $23, the Echo Dot with Clock for $35 (a $25 discount), the standard Echo within $5 of its all-time
low at $55, the larger Echo Studio for $155 and the entry-level Echo Pop back at its Prime Day price of $18.

Of those, the Echo Dot and base Echo are likely your best bets — the former is the "best under $50" recommendation in our smart speaker buying guide, while the
latter is our "best under $100" pick. The Echo Studio is still decent if you want better audio quality, though it's harder to recommend when the Sonos Era 100
is also on sale, while the Echo Pop is essentially a weaker-sounding Echo Dot for only a few bucks less. But if you're building a smart home around Alexa, each
device offers similar functionality.

Amazon Echo Show Black Friday sale

Along those lines, most of Amazon's Echo Show smart displays are also discounted.
</item 72>

<item 73>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$21 at The Verge Store

Verge Deals / Sign up for Verge Deals to get deals on products we've tested sent to your inbox daily. Email (required) Sign up By submitting your email, you
agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy and Terms of Service apply.
</item 73>

<item 74>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
To the extent that past is prologue, I found it very compelling for framing my expectations for what’s to come with the newest and most shocking forms of mass
data collection and use.

Jerry Neumann

“Founder vs Investor,” a recently published non-fiction book, crosses two perspectives on venture-backed startups; entrepreneur Elizabeth Zalman is the founder,
and veteran VC Jerry Neumann is the investor. Together, they share insights on how both sides can best work with one another.

Book recommendation: “How Data Happened: A History from the Age of Reason to the Age of Algorithms,” by Chris Wiggins and Matthew L. Jones

Ten years ago data was “the new oil”. Now it’s something more… read the tech news and you have to wonder if anything else even matters. As a humanist, I hope
so, but I don’t think you can reason about that unless you know the history. “How Data Happened” is that history. Wiggins and Jones cover the idea of data from
the advent of statistics through today.
</item 74>

<item 75>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
You'll see less content cut off, and it isn't as narrow on your eyes. It also has great color and comes with an arm mount that makes it easy to set up.

Jump to a Topic: PC and Gaming Deals, Home and Kitchen Deals, TV Deals, Watch and Fitness Tracker Deals, Headphone and Earbud Deals, Smart Home Deals, Speaker
Deals

Home and Kitchen Deals

We've got the kitchen covered with our Best Blenders, Best Juicers, and Best Chef's Knives guides.

Photograph: Target

Mixers haven't changed much since they were introduced over a century ago, which is always the mark of a great tool. This 4.5-quart bowl model is slightly less
powerful than some, but it's still strong enough to knead dough, cream butter, and whip up big batches of holiday cookies.
</item 75>

<item 76>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Blink Video Doorbell (with Blink Outdoor 4) $ 90 $ 180 50 % off $ 90 $ 90 $ 180 50 % off Blink’s Video Doorbell is the best if you’re looking for a
budget-friendly buzzer that offers motion-activated recording and alerts, night vision, two-way audio, and up to two years of battery life. $90 at Amazon

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

Some more deals to kickstart your weekend
</item 76>

<item 77>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
And while I’ve long been a proponent of MPOWERD’s solar-powered Luci lanterns, I recently picked up the company’s like-minded string lights for car camping and
overnight jaunts in the backcountry when I don’t mind toting a little extra weight with me.

The 18-foot string is certainly not the brightest you can buy — it packs a series of 100-lumen LEDs, whereas your average headlamp might offer 400 — but it can
swap between six different colors and features a 2,000mAh battery for when your phone needs some emergency juice. Best of all, you can charge the lights via USB
or solar, meaning you can spend less time worrying about how to keep them going and more time taking in the vibes.

Memory card holder and reader

Becca Farsace, senior producer

As a video person who is constantly on the move, there is nothing better than the consolidation of gear — especially when it pertains to dongles.
</item 77>

<item 78>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
Hi, friends! Welcome to Installer No. 14, your guide to the best and Verge-iest stuff in the world. (If you’re new here, welcome, you’re my favorite, so happy
you’re here, and also, you can read all the old editions at the Installer homepage.)

I also have for you a rundown of the best tools for managing money, new gadgets from Valve and Humane, way too many writing apps, new stuff from ChatGPT, and
much more.

As always, the best part of Installer is your ideas and tips. What are you into right now? What have you been reading / watching / learning / doing that
everyone should know about? Tell me everything: installer@theverge.com. And if you know someone else who might enjoy Installer, forward it to them and tell them
to subscribe here.

Big week in the Installerverse! Let’s get to it.
</item 78>

<item 79>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The hardcore football fans are pretty much done with the NFL harping about Travis Kelce and Taylor Swift. Reality TV star Rachel Lindsay, a longtime NFL fan,
recently slammed the “obnoxious” coverage, highlighting the “exhausting” uptick in Swifties obsessing over football. But that’s just one example of how fans are
finding this fixation a little too disrespectful towards the sport.

America’s Favorite Video Today

From the league’s humble beginnings in 1920 to the $18 billion juggernaut that it is today, the ride has been rocky with more than just a few small bumps along
the road. But with the ambitious target that NFL Commissioner, Roger Goodell, has set for 2027, is there a new strategy in the 104-year-old league’s master plan
to dominate the world sporting scene?

Why the ‘Traylor’ saga will be the key to Roger Goodell’s $27 billion target?
</item 79>

<item 80>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
EXPERIENCES VS. GIFTS

Another great way to save money is to skip material gifts and instead, grant your time. In many cases, your family would rather spend quality time with you.

Alev recommended planning low-cost activities such as a hike with your family, or attending a free event in your city. Other options can be a holiday movie
marathon with your friends, a free museum with your parents or a volunteering day with your family.

USE CREDIT RESPONSIBLY

Since Plauché is already paying her student loan debt every month, she is avoiding using her credit card this holiday season to avoid carrying more debt.

If using your credit card is your only option, it’s important that you use it wisely.

If you struggle with overspending during the holidays, Alev also recommends setting a budget for each of your credit cards.
</item 80>

<item 81>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Were all of us wrong? Or engulfed in some kind of Baader–Meinhof frequency bias delusion? Had I been researching a nonexistent problem? Were Google results
actually amazing? Truly, I had lost the plot. Was the premise of this piece completely off? Was I the asshole who deserved to be attacked by an alligator?

I began to worry all the people who were mad about search results were upset about something that had nothing to do with metrics and everything to do with
feelings and ~vibes~ and a universal, non-Google-specific resentment and rage about how the internet has made our lives so much worse in so many ways, dividing
us and deceiving us and provoking us and making us sadder and lonelier. Decades of American optimism about the wonderful potential of technology, from the Moon
landing to personal computers to the iPhone, had finally, in the last few years, broken down into comprehensive chagrin at the petty, pathetic, and violent
world enabled by our devices. Was all that really Google’s fault?
</item 81>

<item 82>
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
</item 82>

<item 83>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
But that’s just life while traveling with a dog anyway.

An extension cord for awkward situations

Sarah Jeong, deputy features editor

Anker 321 Power Strip $ 15 $ 26 42 % off $ 15 $ 15 $ 26 42 % off This all-in-one 20W USB-C power cube boasts three AC outlets, two USB-A ports, and one USB-C
port. $15 at Amazon

Nobody wants to carry a power strip or an extension cord with them on their vacation. It’s probably unnecessary if you’re staying in relatively modern buildings
and definitely unnecessary if you’re camping. But sometimes you want to stay in a charming historical hotel or a lovely cabin in the woods, and it’s only when
you go to charge your devices at night that you realize that the only electrical socket in the bedroom is in the corner farthest away from the bed and there’s
already two lamps plugged into it.
</item 83>

<item 84>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
We gave that one a score of 83 back in 2021, though our review found the Echo Show 8 to be a better value for most.

Google Nest Hub

If you're partial to the Google Assistant, Google's Nest Hub is also on sale for $50 at Target and Walmart. That's $10 higher than its all-time low but still
$50 off Google's list price. The Nest Hub is the top overall pick in our smart display buying guide, and we gave it a review score of 89 back in 2021. It has a
7-inch screen, so it's a bit bigger than the Echo Show 5 but should still be compact enough to fit neatly in a bedroom or small office. While it lacks a
built-in camera, that may be a selling point for those who especially sensitive to their privacy (though no smart display is truly privacy-conscious).
</item 84>

<item 85>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
Or, it could have a simpler meaning - the holidays being an opportunity to bring two important people in your life together and get to know each other.

Regardless of what your relationship with your family is like, deciding how and when to introduce your partner to your loved ones is entirely up to you. “I
don’t think there’s ever going to be a perfect time for folks,” Lurie said. “I think it’ll depend on the relationship between the two partners and also on the
family dynamics, and what feels more comfortable for all parties. I don’t think there’s going to be a right or wrong time for the introduction.”
</item 85>

<item 86>
The best gifts to level up a home theater (Polygon, 2023-12-13T16:30:00+00:00)
Govee Envisual TV backlight kit

If you want to add drama and atmosphere to your nightly viewings, consider the Govee Envisual TV backlight kit, which uses a mountable camera to track what’s on
your screen to then project a matching light show behind the TV — almost as if the colors were bleeding off the screen.

Once you’ve got it set up by attaching the camera to either the top or bottom of your TV, you can manage the LED lights with the Govee Home app, or trigger them
via voice commands, thanks to Alexa and Google Assistant support.
</item 86>

<item 87>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Older buildings especially suffer from what I can only describe as loose socket syndrome, where those very convenient modern boxy socket extenders with five
different USB and USB-C charging ports simply cannot stay in place and fall right out of the wall because they’re too heavy. After one (totally pleasant)
vacation where I had to charge my phone, watch, AirPods, and laptop in a weird corner of my room with the plug-in charging hub propped up on a strategically
balanced mountain of books and sham pillows, I bought this Anker combination extension cord / power strip. It’s not a full power strip — just a cube with a few
sockets along with USB and USB-C charging ports at the end of a five-foot cable. I’ve brought it on a few trips since then. It takes up extra space in my
suitcase but each time has left me feeling vindicated about the purchase.

The three prongs at the end of the cable are static, rather than folding flat for easy packing.
</item 87>

<item 88>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Photograph: Aura Frames

Aura makes the best digital picture frames. Photos look great, without being too bright and obvious—you want a digital frame to look like decor, not a smart
display. Aura has a few options, and they're discounted regularly. If you like the mat look, get this one. Aura's newest frame, the 15-inch Walden is $249 ($50
off).

These clever panels top our smart lighting panels guide and are a fun way to add ambient lighting to any room. Each hexagon is an individual light, and you can
connect them in whatever pattern you want. The app lets you control the color scheme, set it to react to music, or set schedules. Just make sure you prep and
use a level to put them on the wall straight!

These modular smart lighting bars can be installed on your wall and arranged into whatever design you want (just make sure you prep and plan properly).
</item 88>

<item 89>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Every Black Friday and Cyber Monday, there’s always a ton of hype about the discounts on big-ticket items — you know, the deals on the OLED TVs, game consoles,
and tablets of the world. But it never fails that many of the ultra-cheap items make for some of the most clutch deals, namely because spending very little on a
small accessory you end up using all the time can be the most gratifying.

This year, throughout the annual shopping weekend, we’re once again keeping an eye out for the best tech deals on those little gadgets and gizmos under $25.
We’ve also got roundups for those working with $50 or $100 budgets, but the items below are pretty much as cheap as you can get in the tech world without simply
buying absolute crap that’s destined to end up as e-waste.

Some of these helpful budget deals include gems like fully compatible MagSafe chargers for the latest iPhones, a colorful smart speaker, Apple’s handy AirTag
trackers, and some staff favorites.
</item 89>

<item 90>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Marvel built its comic book revolution on the back of one idea: rendering colorful superheroes as relatable. In the mid 20th century, DC do-gooders were
essentially square-jawed Sunday school teachers, which let Marvel corner the market on heroes with human depth and fragility. The Fantastic Four were vulnerable
to insecurity and in-fighting. The X-Men represented the cost of bigotry on a wide scale.

But Spider-Man represented this new wave best. Consumed by youthful everyman angst and desperate to find balance in his life, Spider-Man is broadly sympathetic.
We identify with his struggles and his little glimmers of connection and triumph — which makes him the perfect superhero for Thanksgiving. And Spider-Man
writers know it.

Thanksgiving has a complicated history, tied to the roots of American colonialism, and more recently processed through a lens of joyful capitalism. But feeding
friends and family is perhaps one of the most humane acts we can pursue.
</item 90>

<item 91>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

As Thanksgiving fast approaches, Americans are in the midst of writing their menus and buying the ingredients for their lavish feasts. And although it’s a day
filled with food and family, there is another popular tradition that’s held around the holiday: Friendsgiving.

Every year, Thanksgiving is celebrated on the fourth Thursday of the month, with the holiday falling on 23 November this year.
</item 91>

<item 92>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Amazon's October Prime Day sale officially ended on Wednesday, but a few of the deals are still live as we head into the weekend. If you were hoping to check
off a few more names from your holiday gift list or buy something for yourself at a discount, see what remains on sale below. We combed through our coverage
over the past few days to find the best of what's left. While Amazon has returned most of their own devices, like Echos and Kindles, back to their full prices,
a handful of products from other brands like Google, Samsung and Anker, have maintained the lows they hit on Prime Day. Here are the best deals from Prime Big
Deal Days that you can still get right now.
</item 92>

<item 93>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Ray reassured me that I was not crazy. Google results today do feel different from how they felt just five or six years ago for two major reasons. The first was
Google’s response to the disinformation panic around the 2016 election, which involved questioning the notion that the most reliable information could be chosen
by a form of popularity, meaning how many links a site received from other sites. As a result, the algorithm seemed to change its approach to links, especially
when it came to news and sites offering legal, financial, or health advice, and instead paid more attention to what Google came to call E-E-A-T: experience,
expertise, authoritativeness, and trustworthiness.

“E-E-A-T has had a pretty big impact on what types of results you see,” Ray told me. She’s done extensive (and fascinating) research around how certain sites
have fared under these new guidelines: Urban Dictionary, down! Mayo Clinic, up! Some people consider EEAT part of what’s making results better than ever.
</item 93>

<item 94>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It was small and efficient, but it didn’t mesh well with the rest of my audio setup, especially on those sweltering summer days when I barely made it beyond the
confines of my own backyard.

A couple of years ago, however, I splurged on the Sonos Roam. The rugged, pint-sized device is on the pricier side when compared to other Bluetooth speakers,
but it produces solid sound for the size, offers wireless charging, and can automatically jump between my home Wi-Fi network and Bluetooth, a convenience I’ve
come to appreciate when strapping the speaker to my bike and heading out the door.

And while I might not be able to fire off my usual quips at Alexa when I take it into the backcountry — the Roam only supports voice commands when connected to
Wi-Fi — I certainly can still do it poolside with a drink in hand.
</item 94>

<item 95>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Nothing is more frustrating than buying a new pair of headphones, an OLED TV, or a backpack just to find out that you could have gotten it for a lot cheaper
somewhere else. In order to keep customers happy — and prevent them from going elsewhere — many retailers offer price-matching policies where they promise to
match a lower price you’ve found elsewhere. That’s information that could come in handy now that Black Friday and Cyber Monday are just around the corner.

What follows are the price-matching policies for a variety of major retailers. There are a few things to make note of here. First, all price-matching policies
have a number of rules attached to them. We’ve summarized some of the rules here, but you’d be advised to go to the links that we’ve provided and read the
policy carefully. Second, and logically enough, retailers that serve as marketplaces for other sellers, such as Costco, don’t have price-matching policies.

Lastly, there are always exceptions to the rules.
</item 95>

<item 96>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It streams in 4K, supports HDR color, and is compatible with Alexa.

Games and gaming accessories

Mass Effect Legendary Edition $ 12 $ 60 80 % off $ 12 $ 12 $ 60 80 % off A compilation of the first three Mass Effect games repackaged and optimized for 4K with
reduced load times, improved performance, and various gameplay tweaks. $12 at Amazon (Steam code)

Samsung Evo Select microSD card (512GB) $ 25 $ 35 29 % off $ 25 $ 25 $ 35 29 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $25 at Amazon

Staff favorites and miscellaneous tech

ChomChom pet hair remover $ 20 $ 32 38 % off $ 20 $ 20 $ 32 38 % off The ChomChom is a reusable cat and dog hair remover that works great for furniture.
</item 96>

<item 97>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
They deliver even more value to Pixel phone owners as well, who can enjoy exclusive access features like head tracking spatial audio and Google’s Clear Calling,
which reduces background noise during calls.

Google’s Pixel Buds Pro $ 117 $ 200 42 % off $ 117 $ 117 $ 200 42 % off Google’s Pixel Buds Pro are the company’s first earbuds to include active noise
cancellation. They combine impressive sound, great battery life, and good comfort — all without the connection issues of earlier models. And right now, Verge
readers can pick them up at Wellbots for $116.99 ($83 off) with offer code VERGE83. $117 at Wellbots

Speaking of Google gadgets, right now Verge readers can save an extra $80 on the already discounted Google Pixel Watch when they use promo code VERGEPIX80 at
Wellbots, which drops the checkout price to $199.99.
</item 97>

<item 98>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
We also love the clever magnetic tab that attaches the charging cable to the back of the mount, to keep from having to fish around for it. Plus, it's super
sturdy—even on bumpy roads.

Jump to a Topic: iPads, MacBooks, Apple Watches, Beats and AirPods, Chargers, Cases and Accessories.

Phone Cases and Accessory Deals

Check out our Best MagSafe Accessories, Best iPhone 15 Cases, and Best Camera Gear For Your Smartphone guides for other picks.

Lume Cube Mobile Creator Kit 2.0 Photograph: Lume Cube

This kit comes with a Lume Cube light, a compact tripod (that opens up to 55 inches in length), a shotgun mic with a windscreen, and a universal phone mount
with clips to attach all these accessories. It's a great and convenient all-in-one solution if you shoot content with your smartphone.
</item 98>

<item 99>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
For the occasion, everyone can bring a different type of wine – from red to white – and give a few sips from each bottle a shot. If you’re someone who’s a big
fan of wine, you could even end up discovering a brand that becomes your new favourite drink. When hosting the activity, you could make your own charcuterie
board – filled with different meats and cheeses – to pair with wine.

Playing a football game

If your friends have a fun, competitive side, you can take part in another outdoor activity. You and your friend group can host the event in any big outdoor
space you’d like, whether it’s a local park or your pal’s backyard.

In addition, football meets the typical theme of Thanksgiving, as a beloved tradition on the actual holiday is to watch a sports game with the family.

Hosting an early holiday gift exchange

Who’s to say that you can’t give your gifts to your friends a bit early this season?
</item 99>

<item 100>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Aunt May has just gotten out of the hospital, and even noted jerk “Flash” Thompson has given Peter hell for how awful he’s been acting.

Peter, attempting to make things right, opts to cook the Thanksgiving meal all by himself, but mostly succeeds in ruining the kitchen. No worries — Gwen Stacy
and her father, along with a recuperating Aunt May and her doctor, all help out, and the episode concludes with a pleasant dinner. There are no big turns or
twists, aside from Aunt May revealing that she’s publishing a cookbook. It’s just simple, earned solace in a life marked by chaos. Peter even gets a kiss from
Gwen on his porch, a sequence conducted with a John Hughes sense of satisfying romantic flair.

Various Spider-Man comics have also dabbled in seeing what Thanksgiving looks like when you’re young and arachnid-themed, but real life has associated
Spider-Man with the holiday, too. Spider-Man is the only Marvel character to rate a balloon in the Macy’s Thanksgiving Parade.
</item 100>

<item 101>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It’s not the prettiest accessory one can attach to their desk, but it is highly functional.

Charging station

Jess Weatherbed, news writer

I got this as a birthday present from my partner after several months of arguing over our sleeping arrangements. Something about me trailing the charging cables
for my devices in the bed being “dangerous” and “extremely uncomfortable.” Anyway, after begrudgingly acknowledging my poor charging habits, I have to admit
that having this on my desk has had benefits outside of not garroting myself mid-slumber.

My iPhone, Apple Watch, and wireless earbuds rarely run out of juice, as I no longer fall asleep before plugging them in. I’ve also taken to using the charger’s
upright positioning for phones to my advantage — serving as a desk clock, a tiny display for Slack or Discord, and as a hub to remotely control the various
smart devices around my home. It helps me separate the device from being my phone and instead helps me build the habit of it being another tool to boost my
productivity.
</item 101>

<item 102>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
In early 2022, Valve released my favorite video game console. But even I had some gripes. With the Steam Deck, I could — for the first time — play the bulk of
my sprawling collection of video games wherever I’d like. But I tended to bundle it with a huge portable power supply. I also couldn’t quite shirk how much
better games looked on our family’s OLED TV.

And yet, for me, an adult with limited time to play video games alone in a quiet room, nothing could beat the Steam Deck’s freedom. Barring the occasional
diversion, Valve’s handheld PC had served as my preferred gaming option ever since I published our review. Then, last week, the Steam Deck OLED arrived. It’s as
if the Steam Deck team collected a laundry list of complaints about the original, then responded to all of them one by one.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences.
</item 102>

<item 103>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
Fighting sticks can be really pricey. Thankfully, this fighting stick for the Xbox and PC is a great yet affordable option for getting into fighting games. $75
at Woot

The top-selling stuff on Polygon this week

The best entertainment deals this week

If you’re a fan of The Legend of Vox Machina series on Prime Video, you can pick up a two-disc Limited Edition vinyl LP of the soundtrack for just $37.56 on
Amazon, its lowest price to date. The soundtrack is packaged in a full-color gatefold sleeve and even contains exclusive tracks not featured in the series.

We recommend a lot of vinyl during our weekend posts, so it seems fitting that we should point you toward a solid record player. The Victrola Revolution Go
record player is one of the more unique suggestions from our 2023 Holiday Gift Guide and is currently on sale for around $125 in a variety of striking colors.
</item 103>

<item 104>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
Read my review. Google’s Nest Cam with floodlight is $80 off at Amazon, selling for $199.99. This is one of the only floodlight cameras that offers 24/7
recording. It also has on-device AI processing, so it’s quick to tell you if it spots a person, animal, or vehicle. Read my review.

Arlo Essential Spotlight Camera $ 130 $ 350 63 % off $ 130 $ 130 $ 350 63 % off Arlo’s budget line of smart security cameras is a real bargain at $130 for
three, $44 each. They work over Wi-Fi, so they don’t need a hub (although you can connect to an Arlo base station for local storage and Apple Home support).
While only 1080p, they have great video quality, a built-in siren and spotlight, plus excellent smart alert features (although you’ll need to pay a monthly
subscription).
</item 104>

<item 105>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Here are the best Prime Day deals we could find gathered in one place.

Amazon's second Prime Day-like sale event for 2023 kicked off in the wee hours this morning, and it's turning out to be a great opportunity to get holiday
shopping done early. Or, if you missed out on any of the deals from Prime Day in July, this year's "Prime Big Deal Days" will let you make up for that. The sale
has brought back many of the same steep discounts we saw during the summer as well as new sales. We've also put together category roundups for deals on
headphones, tablets, TVs, video games and other gadgets.
</item 105>

<item 106>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Today’s 5.5% rate is definitely an improvement on last year’s 2.9%. But it’s nothing compared to the years preceding COVID-19, such as 2017, where we were
seeing growth of 18% or more.

Inflation is making an impact but not as much as the worry around consumer spending, said Adobe, which said that spending is being led actually by more
discounts to encourage buying, rather than less buying of more expensive products. That leads one to wonder what kind of impact that’s having on retailers’
margins.

“Cyber Week is off to a strong start with Thanksgiving driving a record $5.6 billion in online spend as consumers took advantage of strong discounts and
continued their shopping plans, virtually,” said Vivek Pandya, lead analyst, Adobe Digital Insights, in a statement. “Mobile shopping hit an all-time high, as
shoppers took to their smartphones to get the best deals during holiday gatherings, further solidifying mobile’s growing importance in e-commerce.”
</item 106>

<item 107>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 107>

<item 108>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Don’t get me wrong. I love staring at my dog, but she doesn’t get the enrichment she deserves when her activity levels are tied directly to my ability to give
her undivided attention. That is, until I bought the Pet Fit For Life Plush Wand. It has a toy attached to a long chewable rope that is suspended from a metal
pole. Now, I not only toss the toy about the room from the comfort of my couch but also Trudee is so distracted by chasing it that she doesn’t notice if I am
not making direct eye contact. It’s a win-win.

Verge Deals / Sign up for Verge Deals to get deals on products we've tested sent to your inbox daily. Email (required) Sign up By submitting your email, you
agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy and Terms of Service apply.
</item 108>

<item 109>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon has a bunch of private-label clearance on sale for up to 55 percent off. Want D-cell batteries for $5? Here you go. How about compostable plates for $8?
Giant crayons for $9? A truly hideous fanny pack for $12? The point is, there are 10 pages full of random items to choose from, and all of them are cheap. Go
wild.

Photograph: Amazon

Other Echo Show devices are also on sale, but the Echo Show 8 is our favorite. This product comes with a free trial of Alexa Together, an Amazon service that
aims to replicate the tasks of a caregiver. It usually costs $20 per month. Set a reminder to cancel it if you aren't interested in subsequent charges.

The Echo Studio is the best-sounding Alexa speaker, but it's also pretty expensive. This price matches a low we've seen just once before. It has more powerful
sound in general, but the changes are especially noticeable on the low end.
</item 109>

<item 110>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
Pressures are high for parents and caregivers around the holidays.

That means there’s room for error, according to parenting expert Hannah Keeley, who offered up some of the biggest mistakes parents tend to make at
Christmastime.

In an email she sent to Fox News Digital, Virginia-based Keeley identified the top five holiday blunders that parents often make.

HOME FOR THE HOLIDAYS? HERE'S HOW TO AVOID STRESS AROUND FAMILY MEMBERS, ACCORDING TO EXPERTS

Here are the mistakes Keeley thinks parents should try to avoid.

Diving right in …

1. Creating unrealistic expectations

Parents who make a "must-do" Christmas list that’s a "mile long" at the "first sniff of peppermint mochas" are perhaps setting themselves up for failure — and
Keeley said she empathized with this instinct.

Doing the most could lead to a season of disappointment, she warned.

CHRISTMAS TREE SHOPPING?
</item 110>

<item 111>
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
</item 111>

<item 112>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
The White Company is gearing up for Christmas with a range of new products that can give an extra cosy touch to your home or make affordable gifts to place
beneath the tree. From wreaths and garlands that beckon guests through the door, to warming scents that put everyone in the mood for Christmas, you will be
ready to welcome friends and family throughout the coming months.

The White Company is known for its carefully crafted products and an attention to detail that make it one of Britain’s most cherished lifestyle brands. Their
Christmas collection, available now, is full of festive products that not only make great presents, but can also help place your home at the centre of the
celebrations. Here we share some of The White Company’s festive suggestions and pick out a few of our favourite products from their extensive range

Make your home an open house

(The White Company)

Friends make the season much more enjoyable, so be sure to get your home ready so you can welcome them with warmth and friendship.
</item 112>

<item 113>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
What’s particularly great about this strip, though, is that it supports the newer Matter protocol, which allows you to control the lights with a wide array of
smart home platforms.

Govee LED Strip Light M1 Matter $ 45 $ 60 25 % off $ 45 $ 45 $ 60 25 % off The customizable Govee M1 Matter Compatible LED Strip Light is 6.56 feet long and can
display millions of colors and shades of white. You can also use it to create light patterns that sync with music. $45 at Amazon$48 at Govee

Though they launched last year, Google’s flagship wireless earbuds continue to impress us with their terrific sound quality and good noise cancellation, which
is why they’re one of our favorite pairs of wireless earbuds. We’re also fans because of all the other perks they offer, like multipoint connectivity, long
battery life, and a good transparency mode.
</item 113>

<item 114>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Help for the cook

A multipurpose rice cooker

Victoria Song, senior reviewer

Zojirushi Micom Rice Cooker and Warmer $ 194 $ 233 17 % off $ 194 $ 194 $ 233 17 % off A 5.5-cup-capacity rice cooker and warmer that not only cooks rice but
also comes with a steaming basket to double as a steamer and a cake menu setting to bake cakes. $194 at Amazon

A lot of people will tell you that rice cookers are single-use appliances meant only for rice — they’re wrong. A rice cooker is best at cooking rice, but it can
do a lot of the same things as an Instant Pot. For instance, you can use it to cook hardboiled eggs or oatmeal, steam vegetables, make porridge, make one-pot
meals, and even bake a cake.

I grew up with giant 10-cup rice cookers at home, but I didn’t appreciate how versatile this appliance was until I left the country for college.
</item 114>

<item 115>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
While it’s often viewed as a day for Americans to express what they’re grateful for, that doesn’t mean that everyone will celebrate. More specifically, the
event has been viewed as deeply controversial over the years, due to the contentious history of the first Thanksgiving celebration in the 17th century.

The holiday has been linked to instances of cultural appropriation, with some Americans believing that its history is frequently white-washed, prompting them to
condemn or ignore Thanksgiving as a whole.

However, the holiday itself has inspired another tradition of Friendsgiving – which can be held before, during, or even after the 23rd of November this year.
The activity typically consists of a celebration with close pals since some Americans don’t have the opportunity to return home for the holidays.

Over the years, people have celebrated Friendsgiving in a similar vein as Thanksgiving, with everyone sitting around the table for one big feast. It’s also
often done in a potluck style, with each guest bringing their own dish to contribute.
</item 115>

<item 116>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
But feeding friends and family is perhaps one of the most humane acts we can pursue. It’s less about the spirit of giving, and more about admitting that people
have innate, basic needs, like food and social comfort, and that those needs are best fulfilled when people work in tandem. Honestly, we should try to do it
more on every other day of the year: The number of people volunteering to help feed the homeless and families in need peaks around November and December, but
that energy needs to be carried through the preceding 10 months, too.

Spider-Man represents these needs, even though very few of us have to balance photojournalist work, a fraught dating life, and pummeling Dr. Octopus. Peter
Parker is often the most financially strapped among his Avengers buddies, and frequently the loneliest, too. Those are recognizable traits among many young
people, even those without radioactive-spider powers. When you’re growing up and trying to figure out the world, it’s easy to feel lost and isolated.
</item 116>

<item 117>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Meanwhile Sophie, who was named Ubisoft's content creator of the year, told the BBC she "just wants the games to win".

"We want everyone to be able to play video games that they want to play, we want them to be accessible for everyone," she said.

"Obviously, we're going to have our opinions, but if the end result is good games, that's fine with us."

This Instagram post cannot be displayed in your browser. Please enable Javascript or try a different browser. View original content on Instagram The BBC is not
responsible for the content of external sites. Skip instagram post by cadaea Allow Instagram content? This article contains content provided by Instagram. We
ask for your permission before anything is loaded, as they may be using cookies and other technologies. You may want to read Meta’s Instagram cookie policy,
external and privacy policy, external before accepting. To view this content choose ‘accept and continue’. Accept and continue The BBC is not responsible for
the content of external sites.
</item 117>

<item 118>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
The purpose of the Amazon Echo Frames is obvious: to provide quick access to Alexa no matter where you are because it’s on your face. But generally speaking,
that’s not why anyone wants smart glasses, let alone a pair that costs $389.99 like the Carrera Cruiser model I’ve been wearing for the past week.

For better or worse, most people’s vision of smart glasses is informed by Tony Stark, James Bond, and other iconic sci-fi and spy movie characters: sleek,
discreet devices that have some sort of hidden mixed reality display or the ability to capture the world around you. The original Google Glass cemented that
image, while successors like the Snap Spectacles and the Ray-Ban Meta Smart Glasses have leaned heavily into content creation. But the Echo Frames hasn’t really
ever been quite that ambitious. Like the Bose Frames, Amazon’s approach to smart glasses has primarily been as a pair of open-ear headphones that you can take
calls on, listen to music with, and ask the occasional Alexa query.
</item 118>

<item 119>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
Amazon’s fall Prime Day event is underway. For more deals we recommend across all categories, check out our full roundup here.

Despite what the name might suggest, Amazon’s fall Prime Day event isn’t just a day filled with deals for Prime members. Thanks to competing sales from
retailers like Best Buy and Walmart, everybody can take advantage of steep discounts without needing to pay a monthly premium to join in on the fun.

In some cases, retailers are matching Amazon’s pricing, meaning you can score the same discounts available to Prime members on items like the Kindle Paperwhite
and Echo Pop. There are also terrific deals available on other gadgets, including noise-canceling headphones, tablets, and smartwatches. To make the deal
hunting easier for you, we’ve rounded up all the discounted all of the worthwhile anti-Prime Day deals below.
</item 119>

<item 120>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Spider-Man is the only Marvel character to rate a balloon in the Macy’s Thanksgiving Parade. Other Marvel characters have appeared on floats, but only
Spider-Man has been inflated to 80 feet and pulled through the Upper West Side. (That also makes him the only Marvel character to have his head horrifically
torn open by a tree branch.)

From his first comic book appearance, Spider-Man has been a reminder that life is hard and complicated, and being a superhero doesn’t preclude anyone from
experiencing ordinary frustrations, setbacks, and confusion. But no matter how Spider-Man’s Thanksgiving escapades turn out, they remind readers and viewers
that the holiday is about the hope of mutual connection, support, and nurturing. Even if the girl of your dreams is out of reach and the Green Goblin is on your
case, a table, some friends, and Aunt May’s rad turkey might just make everything better for a little while.
</item 120>

<item 121>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Embrace the magic of Christmas

(The White Company)

From counting down the days with an Advent calendar, to making your own decorations, or simply digging out your favourite festive fashions, the season is full
of little moments that make Christmas so unique, so give yourself time to enjoy the wonder of it all.

This Snowy Advent Calendar will appeal to younger members of the family – a charming penguin with 25 numbered pockets that you’ll have fun filling with treats
and gifts. Made from super soft velboa faux fur, no-one will be able to resist giving it a cuddle when its pockets are finally empty.

You’ll also find an Advent Calendar that comes packed with daily indulgent treats in its 25 drawers. We’ve had a sneak peak and can reveal it contains candles,
shower gels, nail creams and more seasonal scents and wellness goodies – 25 moments of joy!

These days, everyone loves a Christmas jumper, but you can still keep snug with a touch of elegance while dressing for the season.
</item 121>

<item 122>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
“I think anytime that emotions are heightened, with the holidays certainly being one of those times, our expectations are really high,” she said. “We’re
expecting it to be this joyful, happy, perfect occasion. So, we sometimes forget that the holidays come with a lot of stress.”

Despite tensions between relatives at the dinner table, that doesn’t mean your relationship shouldn’t be celebrated. Saba Lurie is a licensed marriage and
family therapist at Take Root Thereapy in California. She explained to The Independent that while there isn’t a right or wrong time to introduce your partner to
your family, the intentions of such an introduction must be clear. Not only should you have already discussed where your relationship is headed, but you should
also tell your partner everything they need to know about your family.

“I think you should tell the person why you’re bringing them home for the holidays, so you’re on the same page about the intentions and what’s motivating the
decision to include,” she said.
</item 122>

<item 123>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Yes, Christmas is tomorrow — and yes, we know you have yet to buy a gift. We understand that life gets busy, though, and sometimes it feels like the holidays
creep up on you out of nowhere. But before you spiral into a full-blown panic attack, take a deep breath. Luckily for you, the internet is filled with a
treasure trove of gift cards, subscriptions, and other great digital gifts you can buy as late as Christmas Day itself.

To help make your life a little easier, we’ve curated a list of some of the best digital gifts we’ve either used ourselves or gifted to our friends and family.
We’ve organized the list by interests, too, so you can find the perfect present whether your loved one is into the arts, exercise, or something else entirely.
That way, you’ll at least be able to gift something more thoughtful than a generic Amazon, Best Buy, or Walmart gift card — even if those are still totally
viable options in our book.
</item 123>

<item 124>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $39.88+ Walmart Target GameStop

Magna-Tiles Jungle Animals (25-piece set) It’s a proven fact that everything is more fun with magnets. Don’t believe us? Just ask any four-year-old child.
Magna-Tiles’ jungle-themed set unites two things most kids love: animals and magnets. How do they work? Who knows? Nor do we think anyone is going to care when
there’s a caiman and magnetic sloth this adorable involved.

Price: $39.99 Amazon Walmart Macy’s

Pokémon Matching Family Pajamas The family that Thunder Shocks together stays together. If your little ones are engrossed in the Pokémon world, then a fun way
to engage with their hobby is with a little dress-up. Who needs cheesy red flannel and holiday PJs when you can wear the many expressions of Pikachu? It’ll make
for much cuter family photos, I assure you.
</item 124>

<item 125>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
This adorable froggy game with lights and sounds feels a bit like that. While it’s recommended for kids ages three and up, you may surprise yourself with how
fun it is even for adults. But us kids-at-heart aside, this little guy’s fidget-friendly fun may be a great fit for children who enjoy sensory toys.

Price: $16.99 Amazon

Pinecil portable soldering iron Safety warning: this one’s just for big kids — like teenagers or early teens if they’re responsible enough. The Pincecil
portable soldering iron is the perfect introductory tool into the world of electronics tinkering. It’s affordable, it heats up quickly, and it allows you to
dial in the exact temperature you need. You can even run it off a USB-C PD power bank.

Price: $25.99+ Amazon Pine64
</item 125>

<item 126>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The question is whether it’s ludicrous fun or just sappy shenanigans? Wahlberg’s Dan Morgan, who has to go on a Las Vegas road trip with his blissfully unaware
family after his cover is blown, dispatching goons while carrying his youngest in a BabyBjorn and stunt driving in a family minivan are positive signs. Michelle
Monaghan (True Detective) plays Mrs Morgan, who quietly thinks her husband is a little vanilla, and the fine Irish actor Ciaran Hinds (There Will Be Blood) goes
full villain. November highlights: The Buccaneers placed a modern teen lens on Edith Wharton’s period marital drama, while Godzilla and pals returned for
Monarchy: Legacy of Monsters and space race alternate history For All Mankind reached the 21st century.

Advertisement
</item 126>

<item 127>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Time for the main event…

(The White Company)

It’s the moment we’ve all been waiting for and, let’s be honest, not everything will go to plan. There may be squabbles and you may not have got round to making
your own Christmas pudding. But there’s so much more to enjoy and you’ll learn to appreciate that, whatever happens, your Christmas will be wonderful just the
way it is.

Of course, it’s kids that make Christmas extra special, and with The Little White Company you’ll find great gifts for the youngest members of the family besides
those friends with newborns. We love their Jingles Reindeer Comforter which is made from recycled fibres and has a squidgy red nose and felt antlers for an
all-over soft and soothing feel.

The White Company also has plenty of affordable gifts for grown ups that make great stocking fillers or presents for those surprise visitors.
</item 127>

<item 128>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
In addition, vendors are also selling a range of goodies – from ornaments to jewellery to scarves – which is the perfect chance to do some early holiday
shopping.

Hosting a movie marathon

Instead of hosting a big dinner, you could opt for another budget-friendly activity at your home: hosting a movie marathon. With the help of your friends, you
can make a list of any horror, romance, or comedy movies that you want to watch for the day. You could also top off the activity off by supplying an assortment
of snacks for your pals, or by cooking a meal all together.

Your movie options can also match the theme of Thanksgiving, with films like A Beautiful Day in the Neighborhood (2019), Toy Story (1995), Addams Family Values
(1993) and A Charlie Brown Thanksgiving (1973). If you want, you could add some Christmas movies to the mix, including Elf (2003), It’s A Wonderful Life (1947)
and Steel Magnolias (1989).
</item 128>

<item 129>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
“I’d recommend pulling your partner aside and saying: ‘How are we doing?’ Like a temperature check,” she added. “Those are points where the two of you can come
and remind each other: ‘We are a team in this.’ Or, the two of you could go on a walk and separate from the family, just for a little bit of time to reset
within the relationship.”

During the holiday season, your partner may be seeing how you interact with your family for the first time. But that’s not necessarily a bad thing, according to
the relationship experts. “I think introducing a significant other to family is a really vulnerable act, and that vulnerability is going to be what allows for
greater intimacy,” Lurie said. “When your significant other sees you with your family, they may see another side of you that they may not have had access to
before.”

(Getty Images)

On the other hand, your partner could learn that your relationship with your parents and extended family members is complex.
</item 129>

<item 130>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
Las Vegas’ frenetic pacing is enthralling for many, but some Twitch users complained that the city’s energy didn’t fit the Twitch demographic. Moni’s UserVoice
post noted that the sensory overload that makes Las Vegas feel like Las Vegas isn’t as alluring for introverted gamers.

“I want to be mindful of the target audience Twitch serves — I would probably assume many of us felt the same about the overstimulation,” Twitch streamer
herokerrey commented. “While I understand in-person events are a hype/stimulating experience, pairing it with one of the most active cities in the world may not
have been the best pick.”

Other users commented that they missed the spontaneous get-togethers that made previous conventions so enjoyable, and that the offsite events like creator
mixers were scattered across the city. One commenter complained that transportation between events took as long as actually attending the events.
</item 130>

<item 131>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
This price matches the lowest we have seen.

Turn anything plugged into an outlet into a smart device with a smart plug. Our favorite mini smart plug from Kasa is on sale—usually available for around $17,
snagging these great plugs for $6 each is a steal. It's easy to control and create routines, and these bulbs work with Google Assistant, Amazon Alexa, and
Samsung SmartThings.

Philips Hue White and Color Ambiance Starter Kit Photograph: Amazon

Philips Hue's smart bulb starter kit isn't a cheap investment, and we usually only recommend it if you're looking for an upgraded kit. But it is a little
cheaper right now to get three bulbs, a smart switch, and Philips' smart home hub, which you can use with older Philips bulbs and other third-party accessories.
It's the lowest deal we've seen on this kit in months.

The Netgear Nighthawk series of routers are well regarded and make up some of the picks in our Best Routers guide.
</item 131>

<item 132>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$20 at Amazon

Epicka universal travel adapter $ 20 $ 25 20 % off $ 20 $ 20 $ 25 20 % off Epicka’s universal travel adapter is an all-in-one adapter that includes four
different plugs that cover over 150 countries. $20 at Amazon

Nothing beats a family Nerf war, and the best way to do it is with a six-pack of single-shot Nerf MicroShot blasters , which is going for just $19.99 ($13 off)
at Amazon. Each derringer-style blaster loads and fires one dart, requiring you to pick your shots carefully before having to reload.

, which is going for just $19.99 ($13 off) at Amazon. Each derringer-style blaster loads and fires one dart, requiring you to pick your shots carefully before
having to reload. Love Letter is on sale at Amazon for $6.29 (around $9 off).
</item 132>

<item 133>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
The White Company is full of Christmas decorations that give your house a seasonal lift, including wreaths, garlands and Christmas lights. We love this gorgeous
pinecone wreath made from a mixture of faux greenery, pinecones and berries. It will add some rustic charm to your front door or can be used as a decorative
element on an interior wall or table.

A winter scent can also set the tone for warmth and friendship and The White Company’s Winter Collection is ideal. The spicy and warming notes of cinnamon,
clove and orange are in a available in a choice of candles, diffusers or oils and you’ll also find plenty of affordable gift options among this collection too.

For an alternative seasonal scent, the Nordic Woods Collection will transport you to a wintery forest with fresh, woody notes of birchwood, the rich warmth of
amber, and the more soothing scent of eucalyptus.
</item 133>

<item 134>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
It’s all explained here.

Most Black Friday return policies extend through January 2024

According to Best Buy, certain products bought now (dating back to Oct. 27) until Dec. 30 may be returned before Jan. 13.

Target will accept most unopened items in new condition within 90 days of purchase.

Walmart has an extended holiday return policy in effect that allows items purchased between Oct. 1 and Dec. 31 to be returned on or before Jan. 31, 2024.

Amazon’s extended return policy is in effect for most items that are purchased between Nov. 1 and Dec. 31. Those items can be returned before Jan. 31, 2024.
However, Apple-brand products purchased in that time frame can only be returned on or before Jan. 15, 2024.

Black Friday likely won’t be your last opportunity to save

There will be amazing deals during Black Friday and Cyber Monday on everything, from tabletop and board games to toys, video games, and more.
</item 134>

<item 135>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
For fans of anyone who is wanting a big, immersive read who is usually daunted by a big, immersive book.

I’m halfway through Ed Park’s long-awaited second novel, and so far, it’s a funny, genre-busting saga that is deeply obsessed with Korean history. For fans of
anyone who is wanting a big, immersive read who is usually daunted by a big, immersive book. Anatomy of a Fall. I reviewed this courtroom thriller when it
premiered at New York Film Festival, and now you can catch it in select cities. A dark, twisty murder mystery that surrenders itself to a much richer set of
questions than your usual whodunit. The best thing in theaters at the moment! (And in general, I recommend going to the theater. Replace your screen time with
the biggest-possible-screen time.)

Crowdsourced

Here’s what the Installer community is into this week. I want to know what you’re into right now as well!
</item 135>

<item 136>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Black Friday is almost here, but we wouldn't blame you if you've felt like it's been here for a while. What was once a one-day event filled with limited-time
deals has grown into a month-long event with a plethora of sales to sift through each day. This year, Amazon, Target, Best Buy and Walmart and several other
retailers kicked off their Black Friday deals early, with some starting as soon as late October. If you're overwhelmed by the amount of discounts showing up in
your feeds, you're not alone.



To help, we at Engadget have collected all of the best Black Friday deals you can shop right now, primarily on tech we've tested and reviewed. These are the
best tech deals you can get this year, on the gadgets we know to be worth your money.
</item 136>

<item 137>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Several other smaller bundles are also discounted between 40 and 50 percent off with different variations of accessories.

Photograph: Govee

Govee makes some of our favorite smart lighting, and this is our pick for a diffused light strip that can be installed on the wall, stairs, or anywhere else in
plain view. It comes with adhesive brackets, so you can make curved shapes like clouds. It supports countless effects in the Govee app and works with voice
commands from Google Assistant or Alexa. Read our Best Govee Lights guide for more.

Monster's digital frame isn't as good as options from Aura or Nixplay, which top our guide to the best digital frames, but we like it better than most other
cheap frames. The 1280p screen gets you crisp photos and you can use Google Assistant or Alexa with it too. If you just can't imagine spending $150 or so on
those other frames, this one works.
</item 137>

<item 138>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
It’ll make for much cuter family photos, I assure you.

Price: $19.99 Hanna Andersson

Custom Face Socks Who doesn’t want to see their loved ones’ faces when looking at their feet? These eclectic socks from DivvyUp make for a silly gift for the
kids or a fun one for an adult when featuring said children. You can choose up to three faces to plaster across a pair of socks in up to 14 colors, and all you
need are some photos with decent resolution and good, consistent lighting.

Price: $24+ DivvyUp

Chatbooks Subscription Photo Book Photo albums are a time-honored treasure, but having the actual time to make them is the hurdle that dooms most family photos
to a life spent dormant in cloud storage. With a monthly Chatbooks subscription, you take photos from your phone and easily assemble them in a 30-page photo
book, one you can have delivered straight to your door with minimal effort.
</item 138>

<item 139>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Thanksgiving Thursday, when stores in the U.S. are closed and many are spending time off work, has become the de facto start of the holiday shopping season both
for those looking to get bargains online and for online retailers to kick off holiday sales deals to meet that demand. But if there is a message from this
year’s Thanksgiving sales, it is that consumers are holding steady, but don’t hold your breath for a growth boom.

Adobe Analytics said that people in the U.S. on Thursday spent $5.6 billion online, which it calculates at an increase of just 5.5% on last year.

Salesforce, which also calculates sales based on data collected by its Commerce Cloud division, noted that globally, online sales reached $31.7 billion with its
U.S. tally at $7.5 billion — both up only 1%. Salesforce’s calculations of average order value were equally modest.
</item 139>

<item 140>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Translation? SEO is now baked into everything. Bastilla, for example, specializes in email campaigns, which he called “deliverability.”

As a person who militantly unsubscribes to any and all marketing emails, I suddenly felt claustrophobic, surrounded by people who annoy the rest of us for a
living. Why does it always seem to surprise me, even after all these years, that the way we behave on the internet is often quite different from how we act in
real life?

I wandered off to wait in line for a drink, where I noticed several people nonchalantly making space in a corner, as if to move out of the way for a bartender
carrying empty glasses. There, squirming along the ground, was the alligator himself, wagging his tail, snout held shut by a thin strip of electrical tape. His
handler was nowhere in sight. It was an unsettling vision, a predator pretending to be just another party guest.

“They should untape the mouth!” someone shouted. “I’m not even scared.”
</item 140>

<item 141>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
But feelings of loneliness spike during the holidays, meaning that there’s a good chance you’ll feel even more like Peter Parker when late November rolls
around.

It’s what makes the Thanksgiving scene in the 2002 Spider-Man film so engaging. That whole movie is an exercise in heart-on-your-sleeve sweetness. Everyone
who’s seen it knows the Thanksgiving dinner rapidly descends into chaos, with Norman Osborn ominously sticking his fingers into Aunt May’s sweet-potato
casserole, figuring out Spider-Man’s secret identity, and delivering a grossly sexist diatribe to his son Harry, leaving Harry and Mary Jane at odds with each
other. Aunt May and Peter clearly wind up with a ton of leftovers after everyone else storms out.

But for Peter, who’s just lost his Uncle Ben and has been facing the initial trials of being Spider-Man, there’s a nice moment of personal respite at the
opening of that scene, where he walks into a room where he knows he’s loved, bearing an offering of cranberry sauce,.
</item 141>

<item 142>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Tile Slim (2022 version) $ 20 $ 35 43 % off $ 20 $ 20 $ 35 43 % off The Tile Slim is as thin as two credit cards, allowing you to stash the simple Bluetooth
tracker in your wallet, passport holder, or luggage. It also features a 250-foot range and, more importantly, compatibility with both Android and iOS devices.
$20 at Amazon$25 at Best Buy

Smart home tech

Meross Smart Wi-Fi Plug Mini (MSS110) $ 18 $ 23 22 % off $ 18 $ 18 $ 23 22 % off With solid performance and support for all of the major smart home platforms,
this affordable Wi-Fi smart plug gives you the basics you need to control non-smart devices for less. It doesn’t have Matter or energy monitoring, but that’s
alright at this price.
</item 142>

<item 143>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Travis Kelce believes the National Football League’s coverage of his rumoured girlfriend Taylor Swift is a bit too much.

Following his game against the New York Jets on 1 October, the 33-year-old Kansas City Chiefs tight end opened up about the NFL broadcast on the most recent
episode of his podcast, New Heights with Jason and Travis Kelce.
</item 143>

<item 144>
14 Best Deals: TVs, Keyboards, Mice, Chargers, and Earbuds (Wired, 2023-10-19T15:56:15+00:00)
It's light, comfortable for a wide variety of hand sizes and shapes, and features a couple of extra buttons without becoming cluttered. It is designed with
esports professionals in mind, meaning it has nice, clicky buttons, hyper-fast response time, and solid wireless connectivity even around 10 feet away from the
receiver.

This gaming mouse has a comfortable chassis; extra thumb buttons; and, perhaps most importantly, a modest price. Even when it's not on sale, it's one of our
more affordable picks, and this deal just makes it even more accessible.

Other Tech Deals

Anker Prime Photograph: Anker

Anker is kicking off its Black Friday sale early with discounts and a buy-one-get-another-50-percent-off promotion. Make sure you use the listed code to snag
the discounted price for each product. We generally like most Anker gear, but standouts include the Anker Prime power bank and the Anker Nano Power Bank.
Anker's tiny 511 30-watt charger is also excellent.
</item 144>

<item 145>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
If you know somebody trying to learn how to code, a subscription to the coding educational platform Codecademy ($29.99 per month) can help them build their
portfolio with online courses, a community, fun events, cheat sheets, and other resources. There’s even a plan for those looking to change career paths, one
that offers all the above as well as technical interview help. That latter is currently available for $120 a year (half off) when you use promo code BYE2023 .

($29.99 per month) can help them build their portfolio with online courses, a community, fun events, cheat sheets, and other resources. There’s even a plan for
those looking to change career paths, one that offers all the above as well as technical interview help. That latter is currently available for $120 a year
(half off) when you use promo code .
</item 145>

<item 146>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
It’s another Prime Day — or Prime Big Deal Days, in Amazon parlance — which means another day to save a dollar or two on some great new gear for your smart
home. Whether you’re looking for a robot helper to clean your floors, an extra set of eyes to watch over your property, or another smart speaker to bark
commands at Amazon’s Alexa voice assistant, there are some good bargains to be had during Amazon’s fall Prime Day event.

As usual, robot vacuums are seeing some decent sales, including on the top-of-the-line models that don’t see discounts as often as the rest of the bunch. (My
advice is to never buy a bot that’s not on sale because they’re always on sale.) Ecovacs’ newest flagship robot vacuum, the X2 Omni, launched last week and is
already $200 off. I’ve started testing it, and it’s an impressive machine; its square shape gives it the advantage of getting into corners better than most
rounder bots.
</item 146>

<item 147>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It was still worth it, though.)

Fuzzy cat bed

Elizabeth Lopatto, senior reporter

Jeeves loves to be in the office with me while I work. (I assume she’s supervising.) Anyway, to make her cozier, I got her this fuzzy cat bed. At first, she was
afraid of it — she’s extremely shy around new people and objects — but now, a year later, it’s her favorite place to sit that isn’t my lap. Usually, she spends
the afternoon snuggled up in it.

Distracting dog toy

Kaitlin Hatton, audience manager

Trudee, otherwise known as My Boss, is notoriously insistent on being the focus of my attention. At any given moment, she has 20 toys strewn about my apartment,
but she will not play with them unless I’m watching her — like literally, no distractions, sitting within feet of her, just staring at her chew on her toys for
hours on end.

Don’t get me wrong.
</item 147>

<item 148>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
This is a great alternative — plus, you feel like kind of a badass when someone asks you to help fix a gadget, and you just pull this kit out of your bag in the
middle of Starbucks and get to work.

Safety cutter

Emilia David, reporter

I admit TikTok made me buy this small safety cutter, but it’s been indispensable to someone who may or may not have an online shopping addiction. The Slice
Micro Ceramic Blade safety cutter’s tiny blade cuts through paper packaging tape cleanly, opens plastic wrapping, and keeps me from going insane opening blister
packaging. It doesn’t damage whatever is inside, which unfortunately happens very often with my regular metal box cutter.

The downside is that it’s so small you may lose track of it if not in use, but it does have a built-in magnet and a handy dandy hole for a keyring. And while it
doesn’t fully slice through a cardboard box, it will still leave a scratch, although that could ultimately damage the ceramic blade if not used properly.
</item 148>

<item 149>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

There are still tons of Apple Black Friday deals you can shop for online; these are our favorites.

Most of Apple’s current-generation devices went on sale for Black Friday — and most of those deals look like they’ll carry over through the weekend and into
Cyber Monday. That means if you were otherwise occupied on Friday, you can still save on iPads, Apple Watches, MacBooks, AirPods and more. Some of the prices
are new lows and many others match the record prices we’ve seen previously. We’ve tested and reviewed nearly every device below, so check out the links to our
full reviews and guides if you need help deciding which deals to snag. These are the best Apple Black Friday deals you can still get today from retailers like
Amazon, Target, Best Buy and B&H Photo.
</item 149>

<item 150>
Here are the shipping deadlines to get your holiday gifts on time (The Verge, 2023-12-18T19:26:44+00:00)
Similar to Walmart and Amazon, be aware that items at Target shipped or sold by third-party retailers can result in longer lead times. Product listings usually
spell out your options for pickup, same-day delivery, and standard shipping — complete with estimated availability times — before you add them to your cart.
</item 150>

<item 151>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
This is key because the loose sockets of older buildings reject the beautiful convenience of folding prongs. There are more than enough sockets for one person,
and with some finagling (and maybe an extra charging brick), it can accommodate two people’s devices.

If you’re traveling overseas, don’t forget to purchase a different plug type for the region you’re going to or pack an adapter.

A portable smart speaker

Brandon Widder, senior commerce editor

Sonos Roam $ 134 $ 180 26 % off $ 134 $ 134 $ 180 26 % off The Sonos Roam is a truly portable Sonos speaker with a rugged design that’s built to withstand the
elements. It also features wireless charging and supports AirPlay 2, Alexa, and Google Assistant. $134 at Best Buy$134 at Sonos

For the longest time, my go-to portable speaker for camping and backpacking was the Ultimate Ears Roll 2.
</item 151>

<item 152>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
Table of Contents Table of Contents Echo, Fire TV, and Kindle deals Apple deals TV deals Laptop deals Headphone and earbud deals Tablet deals Gaming deals
Speaker deals Vacuum deals Kitchen deals Smart home deals Fitness deals Beauty tech deals Drone deals Camera deals Lego deals Gift card deals

UPDATE: Nov. 27, 2023, 5:00 a.m. EST This post has been updated with all of the latest Cyber Monday deals available at Amazon.

Amazon is dragging out the year's biggest shopping holiday(s) into 11 days of deals.

The retail giant began its Black Friday sale in the early morning of Friday, Nov. 17 (a week ahead of schedule) and was on top of making the switch to Cyber
Monday language in the wee hours of Saturday, Nov. 25. Official Cyber Monday mode, which is currently on through Monday, Nov. 27, includes both a ton of deals
carried over from Black Friday plus some new ones.
</item 152>

<item 153>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
If you want to stay powered up on your travels, you need a travel adapter, and this one from Epicka is the budget pick in our Best Travel Adapters guide. It
works in more than 150 countries and has four USB-A ports on the bottom, plus a 15-watt USB-C port on the side. It has dropped this low before, but not for a
while.

Get not one, not two, but four of our favorite smart bulbs for the best price we've seen all year. These smart bulbs are easy to use, beautifully vibrant, comes
with a variety of present colors, and work with Amazon Alexa and Google Assistant.

Photograph: Nanoleaf

We love this light kit for adding fun ambient lighting to any room. Each hexagon is its own light, so you can control and customize the hexagons into just about
any design of your choosing—both in color schemes. and onto your wall. Just grab a level to make sure you put them on straight!
</item 153>

<item 154>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $116.10+ The Shop at The Broad MoMA Design Store

Arteza Gel Ink Pens (60-pack) Some kids will always complain about school and homework, but the right set of pens can make both just a teeny-tiny bit more
enjoyable. These long-lasting gel pens from Arteza are great for writing, drawing, coloring, or just doodling. The metal-tipped pens come in a wide range of
colors, too, with metallic, pastel, and glitter finishes.

Price: $17.84+ Amazon Target Arteza

We’re Not Really Strangers Kids Edition Having deeper conversations with children is rarely easy, but the kids edition of We’re Not Really Strangers is an
enjoyable exercise that gets both adults and children closer to the same wavelength. The thoughtful prompts are likely to elicit unexpected answers from both
you and your kids, and the rainbow-colored pencils are a playful touch.
</item 154>

<item 155>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
Though I think what I appreciate the most about this book is that when it comes to marketing and driving product adoption, even though she introduces four
fundamentals of product marketing, the first and most critical to get right is customer insight. This is almost unheard of given the target market for this book
is an industry where engineering and scale reign supreme.

Scott Hurff

As a writer, Scott Hurff doesn’t always write about product design; but when he does he is able to share his perspective as someone who’s also a product maker
and designer. It is also this intersection that nurtured his book, “Designing Products People Love: How Great Designers Create Successful Products.”

Book recommendation: “Getting Real: The Smarter, Faster, Easier Way to Build a Successful Web Application,” by Jason Fried, David Heinemeier Hansson and Matthew
Linderman

“Getting Real” is an absolute treasure from 2006 and it’s still teaching me things.
</item 155>

<item 156>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hiya, folks, and welcome to Week in Review (WiR), TechCrunch’s digest of the past week in tech news. It’s TC’s column that highlights the major stories over the
past few days, and — we humbly submit — it’s a darn useful resource for folks on the go.

This week, we cover Sam Altman backing a teen’s AI startup, Google’s hardware event (and first impressions of the Pixel 8 Pro), Flexport drama, and the ongoing
FTX fallout. Also on the agenda: Gmail’s harsher rules to prevent spam, TikTok testing an ad-free subscription plan, and LinkedIn going big on AI tools. And
that’s not all.

If you haven’t, sign up here to get WiR in your inbox every Saturday. And if you have, our thanks. Now, let’s get on with the news.
</item 156>

<item 157>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
That’s not bad considering Google’s first-gen smartwatch retailed for $349.99 when it first launched a little over a year ago.

The first-gen Pixel Watch may not be as capable as the new Google Pixel Watch 2, but they have a number of strengths in common. Both offer health and
fitness-tracking features powered by Fitbit, allowing you to enjoy special features like FDA-cleared EKGs. The wearables also support Google services like
Google Assistant and Google Wallet. And now, thanks to the new Wear OS 4 update, you get access to the Google Calendar app, Gmail, and the new Safety Check
feature introduced with the new wearable.

There are some trade-offs, though. The Pixel Watch 2 offers superior battery life, whereas the last-gen model struggles to last a full day. The newer wearable
also sports some new tricks, including Sleep Profiles, abnormal heart rate tracking, and nightly SpO2 features.
</item 157>

<item 158>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
They're soft, but not overly silky and you shouldn't sleep too hot in them. They are made from Global Organic Textile Standard (GOTS)-certified organic cotton
and are Oeko-Tex certified, which means they're tested for and do not contain any known toxic chemicals.

This amazing and gigantic blanket will be the focus of its own story in a few weeks' time. WIRED reviewer Louryn Strampe loves it. True to its name, it's
massive, measuring 10 feet by 10 feet, so it's really easy to share—even if you're a blanket hog like she is. The price matches what we've seen during other
shopping holidays.

Best Prime Day Smart Home Deals

Photograph: Govee

In our Govee Buying Guide, we selected this as the best lamp. It has a modern design and support for Amazon Alexa as well as Google Assistant. You can select
the lighting using your phone or the included remote. This price matches the lowest we have seen.
</item 158>

<item 159>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
A car-friendly charger

Sean Hollister, senior editor

Maybe someday Apple will realize that it wasn’t the brightest idea to artificially limit the reach of its MagSafe charging ecosystem and you’ll be able to plop
your phone on a magical minimalist disc that charges it at high speeds. In the meanwhile, a standard Qi charger is about the best you’ll get — and the bulky but
practical iOttie Easy One Touch Qi does it with the satisfying snap of springs. When you push your phone into its waiting jaws, it depresses a button that
causes those jaws to firmly snap closed on either side of your device. When you want to remove it, you pinch a pair of levers with your finger and thumb to
release as you grab your slab. It’s wide enough to fit practically anything on the market, save an opened Samsung Z Fold. I’ve used one for years with Android
and Apple phones alike, including newer MagSafe handsets.
</item 159>

<item 160>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The spotted white beagle and his adolescent cohort – Charlie Brown, Marcie, Peppermint Patty, and many more – have always transferred easily from a panel on the
page to an animation frame, and this official adaptation has a trademark mix of wry humour, flights of fantasy, and heartwarming camaraderie. Happiness is
Holiday Traditions is a bonus special to close off the third season of the series, and it will stay true to the rule that helps make Peanuts endure: no adults
are seen or heard. Also on Apple TV+: The trailer for Family Plan (December 15), an action-comedy feature where Mark Wahlberg plays a former master assassin who
left the trade and secretly built a new life in the American suburbs as a cheerful husband and father, is goofy as all heck. The question is whether it’s
ludicrous fun or just sappy shenanigans?
</item 160>

<item 161>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon Prime Day Part II is here, and that means a fresh batch of Prime Day deals. Technically Amazon calls this Prime Big Deal Days, but like most people, we
think of it as Prime Day Deux. As usual, most of these Prime Day deals require a Prime membership, but you can snag a 30-day free trial to make the most of the
event. We've been combing Amazon's website to bring you the best discounts on laptops, tablets, kitchen and home gear, headphones, and plenty more.

We test products year-round and handpicked these deals. Products that are sold out or no longer discounted as of publishing will be crossed out. We'll update
this guide regularly throughout Prime Day by adding fresh deals and removing dead deals.

WIRED Featured Deals

Table of Contents

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.

Best Prime Day Amazon Device Deals

The discount will apply automatically during checkout once you meet the $40 order threshold on select products.
</item 161>

<item 162>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 162>

<item 163>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
And if you have, our thanks. Now, let’s get on with the news.

Most read

Altman backs teen entrepreneurs: Sam Altman is among the backers of an AI startup, founded by two teenagers, that’s aiming to assist businesses in automating
workflows in “previously unexplored” ways. Manish writes that Induced AI, founded this year, lets businesses input their back-office tasks in plain English and
converts the instructions to pseudo-code in real time.

Google unveils new hardware: This week was Google’s annual hardware event, where the search and consumer tech giant showed off what it’s been working on.
Christine wrote up a thorough roundup of the news, which included updates on the Pixel 8 and Pixel 8 Pro, Pixel Fold, Android 14, Pixel Buds, Google Assistant,
Bard, Pixel Watch 2 and other goodies.
</item 163>

<item 164>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Made from recycled fibres, and with a detachable hood filled, this down-filled quilted puffer will embrace you in a pillowy cuddle.

When it comes to New Year’s celebrations, you’ll want to make sure your fizz is served in peak condition, ready for those corks to pop. This Champagne Trug is a
party essential. Hand-soldered in nickel-plated stainless steel just fill it with ice and it will chill your Champagne to perfection. It also makes a great
statement piece, announcing that yours is the place to go back to during the festive period and beyond.

Explore more
</item 164>

<item 165>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
$130 at Amazon

Smart speakers and displays

Echo smart speaker (fourth-gen) $ 55 $ 100 45 % off $ 55 $ 55 $ 100 45 % off The best Amazon Alexa smart speaker, thanks to its excellent sound, nice design,
and built-in smart home hub, the Echo (fourth-gen) is a great way to get started with the smart home. Along with being a smart speaker it’s also a Matter
controller, Thread border router, and Zigbee bridge, so it can connect all your gadgets to your smart home. $55 at Amazon

Smart lighting, locks, and more

TP-Link Tapo L930-5 smart light strip $ 35 $ 50 30 % off $ 35 $ 35 $ 50 30 % off A great price for a great smart light strip that works with every smart home
platform including Apple Home.
</item 165>

<item 166>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 166>

<item 167>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is currently available via gift card at Amazon and
Walmart for $71.89 ($8 off).

. In addition to offering all the same benefits as the Switch Online membership, it also grants access to Game Boy Advance, Sega Genesis, and Nintendo 64 games,
as well as DLC content for some titles. Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is
currently available via gift card at Amazon and Walmart for $71.89 ($8 off). Alternatively, you could buy a gift card to a store like GameStop (Amazon,
GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.

Gifts for the adventurers and globe-trotters

Is your giftee in dire need of a screen break?
</item 167>

<item 168>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
However, you don’t need to have a big meal to celebrate your Friendsgiving, as there are many ways to change up your usual plans this year.

Here’s a list of activities that you could do for Friendsgiving that aren’t the typical sit-down dinner.

Shopping at local holiday markets

(Getty Images)

While Christmas is still over a month away, many cities in the US already have their holiday-themed markets up and running. And since Friendsgiving isn’t
necessarily held on the Thanksgiving holiday, why not use it as an opportunity to check out some new shops?

For example, in New York City, Bank of America is currently hosting its annual Winter Village at Bryant Park in Manhattan. At the beloved New York City spot,
there’s a wide variety of food vendors, so you and your friends can take your pick at what you want for dinner and dessert.
</item 168>

<item 169>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
This Sparkle Snowflake Embroidered Jumper is scattered with embroidered snowflakes for a subtler nod to the season, while its comfort fit and a dash of cashmere
adds a layer of snugness to its elegant style.

Appreciate the quieter moments

(The White Company)

Just because it’s a season of fun and entertainment, you don’t have to rush through it all. Find time to relax with a long bath, treat yourself to a lie-in on
Sunday morning or pour yourself a glass of wine as the log fire crackles in the background.

This Motion Sensor Plug In Electronic Diffuser is a great little gadget that delivers the ideal amount of relaxing scent at the touch of a button. Simply add
your favourite scent oil and the motion-activated sensor helps you to control when it’s released, providing a tranquil atmosphere in whatever room you choose to
use it.

When you find time to put your feet up, give your toes some extra comfort and warmth with a pair of Cashmere Bed Socks.
</item 169>

<item 170>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
The Cyber Monday sale promises deals on top gifts with savings of up to 80% on apparel, beauty, tech, toys, and more. Stay tuned for the best deals from the
sale in the coming days.

Note: All newly added deals are marked with a ✨. Deals with a strikeout were either sold out or expired at the time of writing.

TV deals

Why we like it

The best Walmart Black Friday deals typically include giant rollbacks on TVs, and that tradition continues in 2023. Unfortunately, many popular 4K TVs sold out
way before Black Friday officially began, but there are still solid cheap 4K TVs lingering. This 55-inch QLED TV was already affordable at full price and is now
seeing an extra $50 discount, pushing it below $350. Thanks to its extra layer of quantum dots, you'll be able to appreciate rich colors and deep blacks even
during the day.
</item 170>

<item 171>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Was all that really Google’s fault? Or the SEOs? Or was this about something deeper and more human: the will to exploit something so much we destroy it. To
muddy it up, as Babin had put it, but while it worked, to make as much fucking money as possible.

The person who helped me snap out of my confusion spiral was an SEO named Lily Ray. Ray is a 30-something jet-setter with black-line tattoos and an
asymmetrical, dyed blonde pixie cut. I managed to catch her for lunch in Brooklyn between speaking gigs in Chicago and Berlin on a day when she was also
simultaneously managing a 35-person team at her digital marketing agency, posting multiple times an hour on social media, dog-sitting for a Pomeranian whose
“daddies” were at Burning Man, caring for her own mini Australian shepherd, and organizing the house party she was hosting that weekend — a party she expected
to be late for because she first had to drop by a rooftop to perform a DJ set at a different party.
</item 171>

<item 172>
The small and affordable EVs we lost in 2023 (TechCrunch, 2023-12-19T15:08:55+00:00)
Several would-be antidotes to the supersized and high-priced EV trend kicked the bucket this year. That’s bad news for everyone, even if you’d pick a beefy
Cybertruck over something resembling a teeny Kei car.

Cars in general are no substitute for more efficient modes of transportation, including trains and bikes. But the last thing the climate and most budgets need
is another tank-like truck or SUV. Large, heavy electric vehicles demand more materials and energy than smaller EVs; that means more avoidable greenhouse gas
emissions during and after production. Despite these downsides, automakers build big because big sells.

Numerous vehicles from startups and some legacy automakers challenge the “bigger is better” notion via compact designs and smaller price tags. Yet, little
typically comes of their resistance. We observed as much with several ill-fated EVs this year, including the ElectraMeccanica Solo, Sono Sion and Mazda MX-30.
</item 172>

<item 173>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Walmart will match its online Black Friday deals in stores starting November 10.

Will Amazon have a Black Friday sale in 2023?

Amazon will likely have a Black Friday sale in 2023. While the online retailer hasn’t made its deals known yet like Walmart has, Amazon will almost certainly
have deals across all of the types of products it sells, including electronics. We anticipate seeing record-low prices on Amazon devices in particular, like
Echo speakers, Fire TVs, Kindles and more. In years past, Amazon Black Friday deals have brought some of the best prices of the year on our favorite gadgets and
gear, including headphones, tablets, smartwatches, robot vacuums and more.

What other retailers have Black Friday sales in 2023?

Most retailers have Black Friday sales, so you can expect to see Target, Best Buy, and others join Walmart and Amazon in discounting inventory to capitalize on
holiday shopping interest.
</item 173>

<item 174>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
8 authors and their 8 gift book picks for this holiday season TechCrunch talked to eight authors with ties to the startup community to see which books they
would gift this year

Book blurbs have become a central part of the publishing industry: Who better to endorse a book than other authors and thought leaders? In that same spirit, we
asked several writers to recommend books that you and other TechCrunch readers may want to gift this holiday season.

Read on for recommendations from:

The responses have been lightly edited for length and clarity. This article contains links to affiliate partners where available. When you buy through these
links, TechCrunch may earn an affiliate commission.

Jon Evans

You may know Jon Evans as a former TechCrunch columnist or from his engineering and CTO roles, but he is also a novelist. Most of his books are technothrillers
painting travelers caught in tricky situations in exotic locations.
</item 174>

<item 175>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
inflated Getty Macy's Thanksgiving Day Parade takes place in New York Sinclair's DINO balloon flies as the parade passes down 6th Avenue Reuters Macy's
Thanksgiving Day Parade takes place in New York An NYPD officer stands by AP Macy's Thanksgiving Day Parade takes place in New York The Charlie Brown balloon
flies in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York A marching band takes part in the parade Reuters Macy's Thanksgiving Day
Parade takes place in New York A balloon flies in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York A performer in the parade AP Macy's
Thanksgiving Day Parade takes place in New York The Ronald McDonald balloon flies in the parade AP Macy's Thanksgiving Day Parade takes place in New York A
clown performs in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York The Olaf balloon is inflated Getty Macy's Thanksgiving Day Parade
takes place in New York Flag wavers take part in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York Clowns on roller blades perform in
the parade Reuters Macy's Thanksgiving Day Parade takes place in New York The Charlie Brown balloon is
</item 175>

<item 176>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
CLICK HERE TO GET THE FOX NEWS APP

"Even if it's a pine cone covered in peanut butter and bird seed for loved ones to use as a bird feeder, the gift came from the heart and a beautiful lesson was
learned — that’s the best Christmas gift of all," she said.
</item 176>

<item 177>
The best gifts to level up a home theater (Polygon, 2023-12-13T16:30:00+00:00)
If you buy something from a Polygon link, Vox Media may earn a commission. See our ethics statement .

The call of the couch gets stronger every year as new gadgets, movies, TV shows, and streaming services launch. As such, you may find yourself considering how
to curate a space to watch coveted new (and old) releases that doesn’t involve leaving the house, or paying for tickets and reserved seating. You’ll still have
to spend money on snacks, but not nearly as much.

A high-quality home cinema setup summons the most compelling parts of the silver screen into your own living room. Whatever it is you want to watch, upgrading
your home theater hardware and related accessories can enhance your viewing experience.

LG C3 OLED TV

A TV is the beating heart of the home theater experience, and the LG C3 is a compelling sell for cinephiles who want the best possible video quality.
</item 177>

<item 178>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
They come in a range of colours to suit your style and are made from pure GCS-certified yarns to take the chill off your feet. And seeing as everyone loves cosy
socks at Christmas, we think they’re also a great choice for gifting.

For even more cosiness we think you should consider this Faux Fur Throw, made from soft and silky recycled fibres, and matching Soft Fur Hot Water Bottle. They
give so much cuddle comfort on chilly winter evenings that you won’t mind how long spring takes to come around.

Mix old traditions with new rituals

(The White Company)

We all have traditions that are handed down through generations – things like opening the sloe gin after the last day of work or a ceremonial placing of the
star on top of the Christmas tree. This year, why not start a new ritual such as a designated ‘morning in bed’ or an ‘afternoon pyjama party’, to make sure that
Christmas is done your way.
</item 178>

<item 179>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
CHRISTMAS TREE SHOPPING? HERE'S HOW TO SELECT THE PERFECT ONE FOR YOU

"Aside from the time I asked my husband to turn our bathroom into a Hallmark movie and he actually pulled it off, unrealistic expectations around Christmas
usually just set up moms for inevitable disappointment," Keeley said.

"Beautiful family Christmas memories can be made without the drive-in ‘Grinch’ movie, the tacky light tour and the neighborhood Christmas cookie bake-off all in
the same weekend."

Instead, parents should "take it easy and leave plenty of room to relax," said Keeley.

2. Using Christmas as a bribe

While it’s easy for parents to use a message of "be good or else" as a parenting tactic before Santa Claus comes down the chimney, Keeley said this approach
lowers parenting standards.

"I refer to this tactic as ‘stooping to Santa,’" she said. "Don’t lower your parenting standards to bribery, especially around a season and a character that is
supposed to symbolize peace and goodwill on Earth."
</item 179>

<item 180>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
"Many parents make the mistake of teaching their children that Christmas is a time to make a ‘wish list’ and get what they want," she said.

"Many parents make the mistake of teaching their children that Christmas is a time to make a ‘wish list’ and get what they want."

"This is loads of fun, but can often create a big case of 'the gimmes’ in your children."

She added, "Life is balance. It’s about receiving and giving."

As parents guide their kids to create a wish list, Keeley encouraged them to spend equal time creating a list of gifts to give to family and friends.

"Collaborate with them on what they want to give to the people they love, and encourage them to use their imagination and creative ability, not just your credit
card," she said.
</item 180>

<item 181>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
For those into buying books from local bookstores, there’s also a gift card for Bookshop.org .

(Barnes & Noble, Amazon, or Best Buy) might be a good idea. For those into buying books from local bookstores, there’s also a gift card for . For those who
prefer traditional newspapers and magazines, you can gift a subscription to The New York Times or The Washington Post, or publications catered to specific
interests like Cosmopolitan and National Geographic.

Gifts for the creatives

Movie buffs and bibliophiles are easy to shop for, but what do you get the creative type? It’s actually not that hard — just buy them something to help them
create, whether that’s an online course or access to a new tool. Below are a few subscriptions and gift cards creators will love that you can also buy last
minute.

A MasterClass membership (which starts at $10 a month) provides access to classes taught by world leaders and other subject matter experts, including
screenwriters, musicians, and business experts.
</item 181>

<item 182>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Fortunately, the internet is filled with travel-oriented gifts, ranging from the obvious — like airline gift cards — to national park passes.

A GetYourGuide gift card provides an easy way to take advantage of guided tours and fun tourist attractions at various destinations around the world, allowing
your loved one to explore volcanoes like Italy’s Mount Etna or swim with sharks in Cape Verde.

provides an easy way to take advantage of guided tours and fun tourist attractions at various destinations around the world, allowing your loved one to explore
volcanoes like Italy’s Mount Etna or swim with sharks in Cape Verde. A Pack & Go gift card (Amazon and Target) covers almost everything your giftee will need
while on vacation. They can use it on a Southwest Airlines flight, buy gas from Chevron or Texaco if they’re on a road trip, and even book an Airbnb or place a
Grubhub order.

(Amazon and Target) covers almost everything your giftee will need while on vacation.
</item 182>

<item 183>
Here are the shipping deadlines to get your holiday gifts on time (The Verge, 2023-12-18T19:26:44+00:00)
The same thing happens year after year. Things get busy with work, school, and life in general until you’re suddenly up against the clock as you race your gifts
to your local post office, FedEx store, or UPS location. We’ve all been there, but we’d like to be of some help as you plan your next move and begin sending out
your holiday packages.

If you plan on sending your gifts via traditional mail, what follows are the upcoming domestic shipping deadlines for various retailers and shipment carriers so
you can ensure that your packages arrive before Christmas, Kwanzaa, or whatever holiday it is you celebrate this time of year. Hopefully, it’ll help you avoid
some holiday stress, if at all possible.
</item 183>

<item 184>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Forrester has a holistic understanding of the delicate push and pull between the SEOs desperate for clues on how to do their jobs better and the search engine
trying to keep its secret-sauce algorithm proprietary. He also knows a huge range of people in the industry. Like Schwartz, he wanted to emphasize how hard
everyone works. “I’ve lost track of how many people I know who built companies and sold them and have just, like, made wealth,” he told me. “That is not a
40-hour commitment in the week. That is a 400-hour commitment.” (For the record, there are 168 hours in a week.)

These days, Forrester lives in Los Angeles, and he asked me to meet him at one of his favorite restaurants, which felt like a British pub operated by Disney
World, tucked away in a desert strip mall. Inside, every inch was covered in Anglophile paraphernalia, including Union Jack flags, a mural of Big Ben, and a red
phone booth.
</item 184>

<item 185>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
— More on mobile: Salesforce said that for the day, mobile accounted for 79% of all online traffic globally and 82% in the U.S., and that mobile wallets were
really making a mark for reducing some of the buying friction on the smaller devices. Apple Pay saw transactions up by 47% compared to 44% up for all mobile
wallets overall. Social on mobile — think Instagram links, TikTok and Snapchat — has become an influencer in itself. These collectively accounted for 13% of all
traffic referrals to sites. Notably, they are not where the purchases are being made for the most part, though.

“Mobile traffic and sales are soaring as people are on the go once again this holiday weekend,” said Salesforce VP and GM, Retail, Rob Garf, in a statement.
“Consumers are embracing mobile wallets to break down friction between discovering on social and purchasing on mobile.”
</item 185>

<item 186>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
That isn’t necessarily a cause for concern, as long as you inform your significant other about the interworkings of your family dynamics.

“I think that we tend to be our best relational self when we’ve really done the work around understanding all of our past relationships,” Zar explained. “You
can tell your partner: ‘I don’t have a close relationship with my brother, and here’s why. Here are the intentional choices that I’ve made around it.’ Or you
can say: ‘Here’s my chosen family. These are the people who are important to me.’ Your significant other will see that you’ve been introspective and have
takeaways around how you’ve navigated your family’s origin.”

As long as you and your partner have discussed your relationship expectations - both before and during the holidays – introducing them to your family may deepen
your relationship and could be a step in the right direction.
</item 186>

<item 187>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
With this in mind, parents should avoid "processing their frustration around the holidays audibly around the children," she said.

"The ‘mom brain’ is wired to process problems rapidly and move on to solutions," she said. "The ‘child brain,’ however, is wired to process a problem internally
and take on the responsibility."

Said Keeley, "Knowing this, make sure you don’t do any ‘grinchy griping’ out loud to the children. You may see it as temporary venting, but they see it as, ‘Mom
is upset and I’m probably the reason.’"

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Instead, parents should stay calm, find a reason to be grateful and vocalize it, even when frustrations accumulate.

5. Neglecting the ‘give list’

While building a wish list is fun for kids, Keeley emphasized the moral importance of the "give list."
</item 187>

<item 188>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
My harshest assessment of the 200 digital marketers taking shots and swaying to a dancehall reggae band was that they dressed like they lived in Florida, which
almost all of them did.

Take Missy Ward, a blonde in an orange bandage dress so tight she told me she couldn’t take full steps. She laughed as she explained that she’d ordered the
dress on Amazon and hadn’t tried it on until the day of the alligator party. Ward had a feisty, wry energy that made me want to root for her. When she started
doing SEO in 1998, she said, it was “five girls and all dudes.” She eventually sold her company for $40 million. Somehow, in the moment, I was psyched to hear
this. She was being so patient, explaining the history of SEO and suggesting other people for me to reach out to. I should really go talk with that guy across
the room, who had a long-running podcast about SEO, she said, the one in the sky blue polo.
</item 188>

<item 189>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
In the consumer electronics space, we expect most companies to have some sort of Black Friday promotion, so that means you will likely be able to get big-ticket
items from brands like Apple, Samsung, Google, Sony, LG, Sonos and others for much cheaper prices.

Your Black Friday Shopping Guide: See all of Yahoo’s Black Friday coverage, here. Follow Engadget for Black Friday tech deals. Learn about Black Friday trends
on In The Know. Hear from Autoblog’s experts on the best Black Friday deals for your car, garage, and home, and find Black Friday sales to shop on AOL,
handpicked just for you.
</item 189>

<item 190>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
If you are looking for a budget template, Microsoft Office offers a holiday spending-focused version.

COMMUNICATE WITH YOUR LOVED ONES

If you’re experiencing a lot of financial pressure this holiday season, Alev recommends that you try to communicate your feelings to your loved ones.

“One of the hardest things is resentment can build up if you feel like you need to buy gifts for your family and you can barely make your student loan payments,
so bring things up,” Alev said.

Sharing your financial struggles can be hard. If you want to talk but don’t want to share every detail of your financial struggles, that’s okay. Ultimately,
what you want is for your loved ones to understand how you’re feeling.

Plauché just recently started sharing her money worries with her family.

“I have been open with my family, just that I’m not going to be able to give gifts that year,” she said.

EXPERIENCES VS.
</item 190>

<item 191>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Follow us!

Gifts for the bookworms

Obviously, you could just gift a bibliophile a book and they’d probably be happy. But what if you don’t know what your giftee is into or simply want to give
them more options? In that case, a gift card to their favorite bookstore or a subscription to something like Kindle Unlimited, which grants members access to
millions of ebooks and even select audiobooks, is a good idea. That said, we’ve rounded up some of our favorite alternatives below.

For fans of Marvel and DC comics, as well as manga like Fairy Tale, a Comixology Unlimited subscription is perfect. For $5.99 a month, they’ll be able to enjoy
over 45,000 comics and graphic novels, not to mention more than 2,400 manga titles from their phone or tablet. Subscribers also get discounts on select digital
books.

is perfect.
</item 191>

<item 192>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
When it comes to introducing your partner to your family, there’s still some extra planning to be done ahead of time. If you’re travelling this month, you may
need to decide on sleeping arrangements - as opposed to residing in your parent’s house - in order to minimise family stress.

“It would be really helpful to have conversations beforehand, so it’s clear what you are agreeing or not agreeing to,” Lurie explained. “For example, if your
family isn’t comfortable with you bringing someone home and sleeping in the same bedroom, then you and your partner may stay elsewhere. But those would be
conversations that you all need to have together. It really depends on your relationship with your family and with your partner.”

It’s also important to be checking in with your partner while spending time with your family. These check-ins may include some quality time together, so that
any family drama that may arise isn’t hurting your relationship.

“I’d recommend pulling your partner aside and saying: ‘How are we doing?’
</item 192>

<item 193>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
The White Company has a range of nightwear that will add a touch of luxury to any lazy days. This Jersey Piped Printed Classic Pyjama Set will keep you
comfortable from top to bottom, with its soft jersey-blend fabric inviting you to curl up in bed or on the sofa. Both the collared pyjama shirt and trousers are
printed with tiny stars, adding a subtle sparkle to a festive snooze.

For most Christmas rituals, the Christmas tree takes centre stage and The White Company has got this covered too with a spectacular Pre Lit Grand Spruce
Christmas Tree. Standing at 7.5ft tall its high quality faux foliage is an impressively natural-looking shade of green and in-built lights have various settings
for a choice of lighting effects. It’s also quick and easy to assemble and take down, leaving more time for those fun festive rituals.
</item 193>

<item 194>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Come on in and peruse these affordable wares.

Phone accessories and smart trackers

Apple AirTag $ 24 $ 29 17 % off $ 24 $ 24 $ 29 17 % off Apple’s AirTag can help you find your lost items with its ultra wideband technology. You’ll get the best
compatibility with an iPhone, though Apple released an Android app that can detect an AirTag’s location and notify you if one seems to be following you. Read
our review. $24 at Amazon$80 at Amazon (four-pack)

Anker 511 Charger (30W) $ 16 $ 23 30 % off $ 16 $ 16 $ 23 30 % off Anker’s 30W 511 Charger juices phones quickly and is small enough to carry around in a purse.
</item 194>

<item 195>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
The packages also come with booklets so they can learn more about the record, along with access to exclusive discounts. Three-month subscriptions start at $128
and come with a total of four records (one of which is a limited-time bonus).

is perfect for those who love spinning records. Every month, giftees receive vinyl records from their choice of music genre, whether that’s hip-hop, rock, or
jazz. The packages also come with booklets so they can learn more about the record, along with access to exclusive discounts. Three-month subscriptions start at
$128 and come with a total of four records (one of which is a limited-time bonus). Lastly, a Ticketmaster gift card is a present that’ll allow your loved one to
watch their favorite musicians perform live, whether that’s Olivia Rodrigo, Bad Bunny, or The Rolling Stones.

Verge Deals on Twitter / Join nearly 51,000 followers and keep up with the best daily tech deals with @vergedeals. Follow us!
</item 195>

<item 196>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hands on with the Pixel 8 Pro: Darrell took the newly unveiled Pixel 8 Pro for a whirl, and he liked what he saw. While very similar to last year’s model (the
Pixel 7 Pro), Darrell felt that the improved cameras, brighter screen and enhanced AI-powered features made it enough of an upgrade to (potentially) warrant a
purchase — minus the underutilized temperature sensor. Stay tuned for his full review.

Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board,
calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a
report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
</item 196>

<item 197>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
She’s been looking into gifting a used book to her dad and because she loves painting and already has all the tools, she’s working on a painting for her mom.

Other affordable alternatives can be sending hand written notes to your loved ones, buying from thrift stores, hosting a cookie bake off or simply spending
quality time with your family.

___

The Associated Press receives support from Charles Schwab Foundation for educational and explanatory reporting to improve financial literacy. The independent
foundation is separate from Charles Schwab and Co. Inc. The AP is solely responsible for its journalism.
</item 197>

<item 198>
14 Best Deals: TVs, Keyboards, Mice, Chargers, and Earbuds (Wired, 2023-10-19T15:56:15+00:00)
With the latest Amazon-created Prime-themed sale day behind us and Black Friday slowly approaching, the deals world feels a bit like Pippin waiting on the edge
of battle. But that doesn't mean there aren't sales you can score while you wait for winter to come. We've rounded up some of the best deals right now on TVs,
gaming gear, and other electronics.

Special offer for Gear readers: Get WIRED for just $5 ($25 off). This includes unlimited access to WIRED.com, full Gear coverage, and subscriber-only
newsletters. Subscriptions help fund the work we do every day.

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.

TV and Soundbar Deals

Samsung S95C Photograph: Samsung

The Samsung S95C (8/10, WIRED Recommends) is one of our favorite TVs, thanks to its quantum dot OLED panel, which gives it perfect black levels and a
ridiculously bright image.
</item 198>

<item 199>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $119.99 Amazon Best Buy

8BitDo SN30 Pro (Special Edition) The 8BitDo SN30 is more than a small controller best suited for tiny hands. It also oozes nostalgic vibes to make you feel a
bit of what mom and dad did while playing the original SNES — albeit, with modern games on PC or the Nintendo Switch. What’s more, its see-through color schemes
are sure to entice just about everyone, regardless of what year you were born.

Price: $44.99+ Amazon Walmart 8BitDo

Nintendo Switch Lite (Isabelle’s Aloha Edition) The Steam Deck may have ushered in a new era of handheld gaming, but it’s a bit pricey and overbearing for a
child. That said, there’s still no substitute for the simplicity of Nintendo’s Switch Lite and its travel-friendly 5.5-inch display.
</item 199>

<item 200>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Remember when people would break down the doors to get inside Walmart to score the best deals? Isn't civilization nice? Fill up your digital shopping cart
instead with these Walmart Cyber Monday deals on some of the best devices we've tested this year—no door-breaking necessary.

We test products year-round and handpicked these deals. The discounts we show are based on actual street prices at retailers in the past few months. Products
that are sold out or no longer discounted as of publishing will be crossed out. We'll update this guide periodically.

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.

Top Deals

Jump to a Topic: PC and Gaming Deals, Home and Kitchen Deals, TV Deals, Watch and Fitness Tracker Deals, Headphone and Earbud Deals, Smart Home Deals, Speaker
Deals

PC and Gaming Deals

Need a new laptop? We test dozens throughout the year.
</item 200>
=== END ITEM id=052cff55897aafa4 ===
