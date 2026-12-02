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

=== ITEM id=33956770f04eee60 ===
Gold sentences and facts:
Sentence 0: Microsoft also has a stripped-down Elite Series 2 “Core” version for $129.99, which is the same controller in white-and-black, red-and-black, or blue-and-black finishes without the rear paddles, accessory charging case, or extra stick toppers and D-pad.
  Fact 0.0: Microsoft also sells a stripped-down Elite Series 2 'Core' version of its controller.
  Fact 0.1: The Elite Series 2 Core version costs $129.99.
  Fact 0.2: The Elite Series 2 Core is the same controller as the full Elite Series 2.
  Fact 0.3: The Elite Series 2 Core comes in white-and-black, red-and-black, or blue-and-black finishes.
  Fact 0.4: The Elite Series 2 Core does not include the rear paddles.
  Fact 0.5: The Elite Series 2 Core does not include the accessory charging case.
  Fact 0.6: The Elite Series 2 Core does not include the extra stick toppers.
  Fact 0.7: The Elite Series 2 Core does not include the extra D-pad.
Sentence 1: While these models are still quite new, versions that actual humans buy have begun receiving discounts.
  Fact 1.0: The models mentioned are still quite new.
  Fact 1.1: Versions that actual humans buy have begun receiving discounts.

Retrieved items:
<item 1>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The best (and only) deal available right now on the creator-friendly laptop is at Amazon, where you can grab the base M2 Pro model for $2,299.99 ($200 off) with
512GB storage. That’s not great, but hopefully we see better deals before the laptop is no longer available new.

M1 Pro and M1 Max MacBook Pro

For now, the older 2021 MacBook Pros can occasionally be had for some steep discounts that actually make a two-generation-old laptop still worth considering.
You’re unlikely to find any base models still kicking around, but if you want a souped-up configuration on the cheap, you may be in luck.

The 16-inch MacBook Pro from 2021 with 16GB of RAM and an expanded 1TB of storage is available at B&H Photo for $1,799 ($900 off).
</item 1>

<item 2>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
I’ve begun thinking of the 16-inch MacBook Pro as something more along the lines of a portable desktop. That is to say that the M3 Max is plenty powerful for
even most professional uses. The chip also affords the laptop the ability to power up to four external displays, making it a fine workstation option for many.
When it’s time to take your work home (assuming you don’t live in France), you can pop it in your bag and take it with you. I would recommend against taking
your work (and large laptop) home with you every night, but you do you.

https://techcrunch.com/2023/11/06/apple-imac-m3-review/

The new MacBook Pro, which goes on sale this week, was announced at last week’s Scary Fast event, alongside a new iMac and — of course — several members of the
M3 line. That latter bit marked a big departure for the company, following rumors that Apple had planned the initial M3 launch for WWDC.
</item 2>

<item 3>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The supply chain ultimately thought different(ly). What announcing the M3, M3 Pro and M3 Max at once affords the company, however, is options — though less so
for the M3-only iMac.

Between the 14- and 16-inch MacBook Pros, you’ve got all three configurations covered. Presumably an M3 Ultra is also on the way in the not-too-distant future,
but will almost certainly be confined to desktops like the Mac Studio, and Mac Pro, owing to the limitations of system architectures. Apple also recently shot
down rumors surrounding a 27-inch iMac. The 14-inch MacBook Pro can be configured with any of the three new chips, while the 16-inch is limited to just the Pro
and Max.

Apple sent us the 16-inch with the M3 Max. The company, understandably, likes to put its best foot forward with this stuff (so yes, it’s also the Space Black
model).
</item 3>

<item 4>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Apple has at least one more trick — or possibly a treat — up its sleeve this year. On October 30, the night before Halloween, the company is hosting another
event. This one is dubbed “Scary Fast,” which is a strong indicator that Apple will have some speedy new hardware to show off. Unusually, Apple is holding this
event in the evening. It starts at 8PM ET.

This year's iPhones and Apple Watches are out in the wild already, but Apple has a bunch of other product categories that it could focus on here. There's always
the chance that we might get iPad updates. But, if rumors are to be believed, Apple's focus during the Scary Fast event will be on Macs and a fresh batch of
chipsets to power them.

M3 chip

Apple won't be talking about speed advancements without having new hardware to discuss. That could all start with upgraded chipsets.
</item 4>

<item 5>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
Its M2 processor didn’t kick-start a revolution like the M1 generation, but it’s a great performer for any user outside of more demanding creatives.

It does have some slight downsides, like slower storage in the base 256GB configuration and a notch cutout in its otherwise excellent screen. But even so, there
hasn’t been a more travel-friendly laptop offered by Apple since the days of the polarizing 12-inch MacBook, and this one’s good enough to be the No. 1 laptop
we now recommend in our buying guide.

The newer 15-inch MacBook Air with M2 is a lot like a blown-up 13-inch Air, and judging from our glowing review, there’s nothing wrong with that. Like its
smaller counterpart, it has an M2 chip, two Thunderbolt 4 / USB-C ports, MagSafe charging, and its base model comes with a 256GB SSD and 8GB of RAM.
</item 5>

<item 6>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The latter model also features an expanded port selection, from two USB-C ports to four. It’s almost like getting an M2 Pro-powered MacBook Pro 14 but in
desktop form. However, keep in mind that buying any Mac Mini means you have to provide your own mouse, keyboard, and monitor.

Right now, the base M2 Mac Mini is selling for a new all-time low of $479 ($120 off) at Amazon and B&H Photo, while the M2 Pro version is selling for a
respectable $1,149 ($150 off) at B&H Photo. The M2 Mac Mini remains a great value for a desktop computer, with the M2 Pro version functioning like a baby Mac
Studio for much less.

Related The best thing about my Mac Studio is its mustache
</item 6>

<item 7>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Have you tried typing in gloves? Not easy.

Apple describes the new color in the most Apple way possible, “The finish features a breakthrough chemistry that forms an anodization seal to greatly reduce
fingerprints.” The company hasn’t perfected the wholly fingerprint-proof surface, but the new finish does an excellent job keeping things to a minimum.

Camera

Both new Pro models are built around Apple’s Liquid Retina XDR display. The 14-inch sports 3024 x 1964 pixels to the 16’s 3456 x 2234 pixels — both come out to
a pixel density of 254 ppi. The 15-inch Air, meanwhile, has a 224 ppi density. The 16-inch system’s display is largely unchanged from the 2021 model. It has a
1000 nit sustained brightness and 1600 nit peak with HDR (high dynamic range) content. For SDR (standard dynamic range) content, however, brightness has been
bumped up from a 500 to 600 nits max.
</item 7>

<item 8>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
It has only been a year since the most recent iPad Pro debuted. Other than a few small tweaks, Apple only really swapped in the M2 in place of the M1. The next
iPad Pro will probably need more changes to make it more palatable for anyone who picked up the previous two models, which means Apple might need more time to
get it ready. If that's the case, the company might be content to give the iPad Pro a spec bump for the time being.

Other iPads could also get a refresh at the event, just in time for the holidays. We won't have to wait too long to find out either way. We'll have full
coverage of everything you need to know from the Scary Fast event at Engadget, so while you're waiting for Halloween trick-or-treaters to show up, slip into
your jammies, grab a mug of cocoa and join us on Monday evening.
</item 8>

<item 9>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
That could all start with upgraded chipsets. It's been nearly 17 months since Apple's M2 system on a chip (SoC) debuted. With many manufacturers having an
annual cadence for their chipsets, it may be time for Apple to move onto the next generation. (No, shoving two M2 Max chips together isn't quite the same
thing.) For what it's worth, the M2 series debuted 19 months after the M1. So, if Apple announces the M3 at the Scary Fast event, the latest SoC would be
arriving after a similar period of time.

Apple analyst Ming-Chi Kuo has suggested that "M3 series MacBook Pro" will be the focus of the event, indicating that the company will have more than one new
SoC to reveal. As such, there's a chance that we could see an M3 Pro and maybe even an M3 Max during the Scary Fast showcase.
</item 9>

<item 10>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
I never go on a trip without the Belkin MagSafe camera mount.

The on-board speaker and microphone systems, meanwhile, remain mostly unchanged from the 2021 M1 Pro. There are six speakers, with two large grilles on either
side of the keyboard. The system supports both Spatial Audio and Dolby Atmos. It’s not an exceptional speaker system, but it gets the job done. The Pro also has
a three-mic array with directional beamforming.

M3 Max

The M3 line is the first of Apple’s desktop chips to be created using the 3nm process, following the iPhone 15 Pro’s lead. Apple has employed the 5nm process
since the 2020’s M1 introduction. The new process brings performance gains with less power consumption, and the Mac is the first PC line to employ the
technology.

Gaming continues to be an important narrative for Apple’s silicon journey, and it was very much at the heart of last week’s M3 announcements.
</item 10>

<item 11>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
That’s a nice bump over the M3 iMac’s 3024/11810. In our Mac Studio review, the M2 Ultra got 2819 single and 21507 multi-core. Taking a step back in time to
Geekbench 5 (which we’ve been running on M-series systems from the outset), the M3 Max gets a single-core score of 2323 and 23190 on the multi-core. That’s a
big performance increase over the M3 iMac’s 2191/10619 and the M2 Max 14-inch Pro‘s 1952/15249.

The M3 Max powering our Pro sports 16 CPU cores — that’s 12 performance and 4 efficiency — while the GPU packs in a whopping 40 cores. On Cinebench 2024, it
scored 142 for single-core and 1693 with the multi-core, compared to the M3 Max’s 138/617. You can see a pattern emerging.
</item 11>

<item 12>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Apple fans love a new color. In the case of the MacBook line, it could be attributable to the fact that there’s little variation in the laptops’ aluminum
design. The last few generations have traded almost exclusively in space gray and silver (dark and light gray, essentially). The new Airs opened this up a bit,
however, with the addition of starlight (a subtle light-gold) and midnight (a much darker gray). The space black is a nice addition. It gives off a nice glow
when the light hits it. The biggest thing here, however, is the fingerprint factor. The Airs I’ve tested were silver and starlight, so I can’t really speak to
this directly, but the midnight Air is a notorious fingerprint magnet. There are pages and pages of conversations about it on Reddit, including “tips” for a
fingerprint-free midnight Mac. Have you tried typing in gloves? Not easy.
</item 12>

<item 13>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Both Kuo and Gurman have indicated that will be the case.

Gurman pointed out that the 13-inch, 14-inch and 16-inch MacBook Pro all currently have extended shipping times on Apple's web store. That's often an indicator
that the company is winding down the supply of existing products. Furthermore, Gurman reported that Apple has been testing M3 Max and M3 Pro MacBook Pro models.
Those could now be ready for prime time.

However, Kuo doesn't expect Apple to have a huge inventory of new MacBook Pro units to sell this year. He previously didn't anticipate that Apple would start
selling M3-powered laptops before the end of the year due to limited supply of between 400,000 and 500,000 units. Unless demand drops, Kuo said supply may
remain tight until early 2024.
</item 13>

<item 14>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
However, this version is fairly bare-bones—it doesn't come with a Touch ID button or the same function row keys as the M-series MacBooks (that model isn't on
sale, sadly). But it does come with the standard keys like playback controls, a Mission Control key, as well as a number pad. This is also the lowest price
we've tracked for this keyboard, so far.

Apple Studio Display Photograph: Apple

The Studio Display (9/10, WIRED Recommends) has a spacious 27-inch display that's perfect for juggling multiple apps at the same time and a 5K resolution that's
stunningly sharp (there's no HDR though, so colors look slightly more contrasty and saturated compared to the neutral tones on Apple's Pro Display XDR).
Although it's pricey, this is an excellent monitor for those who want a really accurate and sharp screen. Equipped with a 12-megapixel camera, along with
built-in mics and speakers, it's ideal for video calls too.
</item 14>

<item 15>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
It’s simple math. People can’t get enough of the things. The Pro has three Thunderbolt 4/USB-C ports to the Air’s two. Also, for some reason, all of the ports
(save for the headphone jack) are all on the same side with the Air. Things can get crowded fast. Both systems have the latest MagSafe connector — though I’d
like to point out that despite being a bespoke charger, you’re able to top the laptops up faster via Thunderbolt. The other important addition on the Pro side
is an HDMI port, which is key for the aforementioned external display support.

From an industrial design perspective, not much has changed here from the 2021 model. Apple settled into a look it likes, balancing rounded edges with a flat,
almost boxy design that isn’t dissimilar from the iPhone in that respect. On top is the familiar reflective Apple logo, while “MacBook Pro” is etched into the
bottom.
</item 15>

<item 16>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
GPU updates were the centerpiece of the news for several reasons. One is a feature the company calls Dynamic Caching. Apple writes,

With Dynamic Caching, only the exact amount of memory needed is used for each task. This is an industry first, transparent to developers, and the cornerstone of
the new GPU architecture. It dramatically increases the average utilization of the GPU, which significantly increases performance for the most demanding pro
apps and games.

More simply put, the idea is allocating just the right amount of local memory to a given task. It’s something Apple has been working on for a while. The other
two additions should be more familiar for anyone who’s spent time behind a game controller. The first is ray tracing, a feature designed to bring added realism
to the gaming experience, though more accurate depictions of lighting and reflections.

That feature is now hardware-accelerated, along with mesh shading. The triangle computer shader makes processing complex geometrical images more efficient.
</item 16>

<item 17>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
But if you want to buy new and you’re looking to save whatever you can, here are the best MacBook Air, MacBook Pro, and Mac Mini deals available right now.

A note about discounted Intel-based Macs At this point, we don’t recommend buying any older Intel-based Macs. Retailers may try to tempt you with very low
prices on leftover new or refurbished stock, but there’s a reason nobody wants them anymore. They’re completely outclassed by all the newer models, unless you
have some super-niche Windows Boot Camp needs — and even then, consider what Windows apps you really need and if they work with Parallels.

The best MacBook Air deals

M1 MacBook Air

The MacBook Air is Apple’s entry-level laptop. It’s best suited for typical productivity work, with a comfortable keyboard, an excellent trackpad, and all-day
battery life.
</item 17>

<item 18>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
However, it starts with just 8GB of RAM and lacks the third USB-C / Thunderbolt port found on the M3 Pro and M3 Max models (as well as Thunderbolt 4 speeds).

The M3 MacBook Pro may be a bit of an odd middle child in some ways, but it’s still a very good laptop — especially if you can get it on a deal that puts more
price distance between it and the M3 Pro version. We’ve already seen the base model with 512GB of storage on sale for $150 off during Black Friday and Cyber
Monday, and right now, it’s actually available for an even better $1,399 ($200 off) at Amazon, Best Buy, and B&H Photo. The 1TB configuration is also selling
for its all-time low of $1,599 ($200 off) at Best Buy and B&H Photo, while the configuration with base storage and 16GB of RAM is selling for $1,599 ($200 off)
at B&H Photo.
</item 18>

<item 19>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Microsoft Surface Pro 9

A configuration of Microsoft's Surface Pro 9 with an Intel Core i5-1235U processor, 16GB of RAM, a 256GB SSD and Microsoft's Surface Pro Keyboard is on sale for
$1,000 at Best Buy. That's $540 off Microsoft's list price. If you don't need the keyboard, a variant with a faster Core i7-1255U chip is down to a new low of
$1,097 at Amazon, Microsoft, B&H and other retailers. That's roughly $200 off the config's usual street price. Another Core i7 model with 512GB of storage is on
sale for $300 more.

In any event, the Surface Pro 9 tops our guide to the best 2-in-1 tablets. While its 12th-gen chip is about to be two generations old, this is still the device
to get if you want the functionality of a laptop in the slim, touch-enabled design of a tablet.
</item 19>

<item 20>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
You can get all of those in a $59.99 accessories pack, which turns the Elite Series 2 Core back into a standard Elite Series 2, but that sets you back $10 more
than just going for the Elite Series 2 to start with.

You must also be aware that the Elite has a bit of a reputation for lackluster quality control, with horror stories from users about going through multiple
replacements under warranty. Microsoft extended the controller’s warranty from 90 days to a year in late 2020 to help address concerns, but buying an Elite
Series 2 may still feel like a slightly risky proposition. However, when you nail that perfect sequence — switching to your pistol and landing a headshot with a
quick pop-pop of the hair trigger while your thumbs stay firmly planted on the sticks — it can feel worth it.
</item 20>

<item 21>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The Ultra, for example, is for all in intents and purposes, two Maxes stitched together. There are other factors at play as well, like the fact that Mac Studio
and Mac Pro do a better job with heat dissipation, while the MacBook Pros are more equipped than the fan-less Airs, which throttle performance more quickly due
to heat.

There are still a handful of ways, however, that even the baseline M3 will outperform the M2 Ultra. Two clear instances are ray tracing and mesh shading, which
were previously software-accelerated.

With Blackmagic Disk Speed, which measures SSD performance, the 16-inch Pro scored 6367 write and 5057 read speeds, vs. the Mac Studio’s 6648/5716. Running
Geekbench 6, the system scored 3149 on the single-core test and 21269 multi-core. That’s a nice bump over the M3 iMac’s 3024/11810.
</item 21>

<item 22>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
This thing is going to get you through your next flight, no problem.

However, if you’re flying a lot and want a MacBook travel companion, I still recommend the 15-inch Air. It continues to be the best MacBook for the vast
majority of users. The 14-inch Pro is worth looking at gaming is important — though I’m still a long way off from recommending any Macs are pure gaming
machines. The 16-inch is the pick for those who really need to up their professional game, but still need some portability. For pure desktop power, the Mac
Studio and Mac Pro with the M2 Ultra is still king — until the M3 Ultra rolls out.

To state the obvious, the 16-inch MacBook Pro with M3 Max is the most powerful Apple laptop, ever. You’ll still get more performance out of the M2 Ultra in the
Mac Studio, but for most intents and purposes, this is the desktop of laptops. It’s big, heavy, expensive and powerful.
</item 22>

<item 23>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Gurman suggests we'll see USB-C versions of the Magic Trackpad, Magic Mouse and Magic Keyboard at the event.

This makes a lot of sense. Apple ditched the Lightning port in all iPhone 15 models, while it started adopting USB-C on iPads several years back. The company
also recently unveiled an Apple Pencil that has a USB-C charging port. This change was prompted by European Union rules that require a standard charging port on
certain devices. Having the same port on all Apple devices and accessories will mean consumers have fewer types of cables to worry about.

iPad Pro

Nathan Ingraham / Engadget

While Gurman may have poured cold water on the idea, we can't disregard our hunch that we'll see at least one iPad at Apple's event. With the focus likely to be
on M3-powered products, the chances are that any new iPad will be of the Pro variety with one of those chips inside.
</item 23>

<item 24>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
We recommend the M3 for anyone who wants some of the Pro features but doesn't want to drop almost $2,000 to get it.

This MacBook Pro (9/10, WIRED Recommends) is less than a year old, but we only recommend it if you can find it for under $1,800. It packs all the same features
as the latest version and the M2 Pro is more than capable of handling graphically demanding and intensive tasks. This is also the lowest price we've tracked for
this specific configuration.

This M3 Pro MacBook Pro is similar to the other model that's on sale. It just has a larger screen, a more powerful CPU, and slightly better graphics. Apple's
brand-new M3 chips are available in three different MacBook tiers—the M3, M3 Pro, and M3 Max (9/10, WIRED Recommends). They're all included in our guide to the
Best Laptops.
</item 24>

<item 25>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
It’s certainly a system that’s likely to last you a while. It’s true that Apple is currently on a one-year upgrade cycle for it first-party M-series chips, but
it’s genuinely tough to imagine and advanced as pronounced as the one it made from Intel to in-house silicon happening any time soon. There’s no such thing as a
future-proofed laptop, so the best you can hope for is one that will give you good mileage. That certainly applies here.

Along with building new chips, Apple has spent the last few years listening to consumers in a way it hadn’t for decades. That means finally updating the camera,
building a better keyboard (the class action settlement probably tipped the scales as well) and ditching the well-meaning but ultimately ineffectual Touch Bar
altogether.
</item 25>

<item 26>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Back in April 2021, the company finally started bumping its webcams from 720p to 1080p. It was a long-awaited refresh for a company that puts so much emphasis
on its mobile imaging. The new hardware was coupled with improvements brought on by the M1’s on-board digital signal processing. While the camera hardware has
remained the same since, updates to the chips have further tweaked picture quality. As it stands now, the webcam is totally fine, and the addition of portrait
and studio lighting modes further improve its. Portrait mode does still have some trouble with edges. I wear over-ear headphones while podcasting, and it hasn’t
quit figured out what to do with the gap between the band and my head.

Frankly, however, Apple’s biggest enemy here is itself. Continuity Camera is a game changer for many. The system lets a mounted iPhone take over webcam duties,
and there’s really no comparing the two. I never go on a trip without the Belkin MagSafe camera mount.
</item 26>

<item 27>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Check out our guide to iPads here.

MacBook Cyber Monday deals

MacBook Pro (14-inch, 2023, M3)

The base model, 14-inch MacBook Pro with the new M3 chip just came out in October but is $150 off for Cyber Monday. After testing the new chip, we think the
base model with 8GB of RAM may quickly get bogged down. If it's within your budget, we recommend the model with 16GB of RAM, which is $150 off at B&H photo. And
if you upgrade to a model with the M3 Pro chip for an even speedier experience — you'll get a $200 discount as it's down to $2,199 at B&H Photo. We gave the new
M3 MacBook Pros an appreciative review and named them the best option for creatives in our buyer’s guide.
</item 27>

<item 28>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
Where the standard controller uses an unassuming plastic build, the Elite mixes higher-quality plastic with rubberized grips and bits of metal. Combine this
with its built-in rechargeable battery, and the Elite is noticeably heavier than its cheaper brethren. It also comes with a charging dock and zip-up case with
passthrough charging.

The Xbox Elite Series 2 is made from premium materials but has a nice, subdued aesthetic. The metal, dish-like D-pad is a small work of art. Sadly, however,
it’s a far cry from the best D-pad around. The four removable paddles on the rear sit beneath the trigger locks and charging dock pins.

As excellent as the fit and finish are, the key components that may give you a competitive edge are the hair-trigger locks and rear paddle buttons. In theory,
the hair trigger gets shots off faster when playing shooters, and the rear paddles allow you to jump, crouch, reload, etc., without taking your thumb off the
right stick for aiming.
</item 28>

<item 29>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
However, you can also get a tricked-out M1 Max (10-core CPU / 32-core GPU) model with 64GB of RAM and 2TB of storage for $2,499 ($1,800 off) at B&H Photo. I
know that’s not exactly affordable, but that laptop once sold for $4,299 and still performs well in 2023.

The best Mac Mini deals

The latest Mac Mini comes in a base configuration with Apple’s M2 processor or in a more powerful configuration with the M2 Pro. It’s an excellent upgrade to
one of the most affordable yet performant desktop computers you can get (as long as gaming isn’t your priority). The M2 Mac Mini starts with 8GB of RAM and a
256GB SSD for $599, while the M2 Pro model features a superior processor plus gigabit ethernet, 16GB of RAM, and 512GB of storage for $1,299.

The latter model also features an expanded port selection, from two USB-C ports to four.
</item 29>

<item 30>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
This helps if you’re working on pro-level tasks like video editing but can’t spend the premium that Apple charges for its bigger Pro models.

The Razer Blade 14 earned an 8/10, WIRED Recommends award in our review. It has a gorgeous 16:10 display, plenty of USB ports, a full-size HDMI output, and an
Nvidia RTX 3080 Ti, with the option to upgrade to the 40-series, giving it plenty of power to tear through the toughest games. It's the laptop WIRED reviewer
Eric Ravenscraft used through Starfield's launch weekend; it has proven its worth already.

Photograph: Das Keyboard

You may have to click on “See More Buying Options” to see this deal. The Das Keyboard MacTigr pairs well with Apple's laptops and PCs. It has a dedicated Mac
layout, Cherry MX Red switches, a two-port USB-C hub, and a high-quality, all-metal build. It rarely goes on sale.
</item 30>

<item 31>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The triangle computer shader makes processing complex geometrical images more efficient. That, in turn, allows for higher-quality graphics and more scene
detail.

The results are impressive. I’ve been spending a bit of time with the Soulslike title, Lies of P. It’s basically Pinocchio with more swords. It’s of a small –
but increasing – number of day-and-date releases for macOS. A couple of years ago, it would have been inconceivable for the operating system to get the game the
same day as PS5, Xbox Series X/S and Windows. That said, the macOS gaming library still has a long way to go.

Indeed, the gameplay was smooth and detailed – something that also would have seemed impossible not all that long ago. Sony’s PS5 DualShock controller connects
seamlessly and makes for a fun portable gaming experience.

One thing I noticed during last week’s presentation is that Apple is leaning less heavily on Intel comparisons.
</item 31>

<item 32>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
M2 MacBook Air

As for the newer, fancier 13-inch MacBook Air with M2, the base model with 256GB of storage and an eight-core GPU recently got a price drop. Along with
introducing a 15-inch M2 Air, Apple announced during this year’s WWDC that the 13-inch model now starts at $1,099 instead of $1,199. As for deals, the 13-incher
is currently selling for $899 ($200 off) at B&H Photo, Additionally, Best Buy and B&H Photo are offering an equal diacount on the upgraded configuration, which
can be had with a 512GB SSD and 10-core GPU for $1,199 ($200 off).

The M2 MacBook Air is a super slim and light laptop with a 1080p webcam that’s actually usable as well as a handy magnetic charger that frees up one of its
precious two USB-C ports.
</item 32>

<item 33>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The Max comes in both 14-core CPU/30-core GPU and 16-core CPU/40-core GPU flavors. Again, the one I am typing this on falls into the latter camp. That also
means 48GB of memory and 1TB of storage by default. It’s a $4,000 computer, as configured. If you want to bump the memory and storage up to 128GB and 8TB,
respectively, it comes to $7,200. That’s a pretty hefty increase from the base level 14- and 16-inch models, which run $1,600 and $2,500 to start.

Apple lowered the barrier of entry for the lowest end model, but — as ever — upgrades start to add up quickly. We’re talking about a real investment here for
you — or better yet, your company. It’s certainly a system that’s likely to last you a while.
</item 33>

<item 34>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
You can, of course, spec them up the wazoo if you’re willing to pay more, as exhibited by the review unit Apple sent us of the 16-inch model, which cost an
eye-watering $7,199.

While these models are still quite new, versions that actual humans buy have begun receiving discounts. The 14-inch MacBook Pro in its base configuration with
the M3 Pro (11-core CPU / 14-core GPU), 18GB of RAM, and 512GB SSD is currently on sale for $1,749 ($250 off) at B&H Photo. A similar version with 1TB of
storage and a 12-core / 18-core M3 Pro is down to $2,149 (also $250 off) at B&H Photo. As for the base 16-inch MacBook Pro with the M3 Pro (12-core CPU /
18-core GPU), 18GB of RAM, and a 512GB SSD, it’s selling for $2,249 ($250 off) at Amazon and B&H Photo.
</item 34>

<item 35>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
However, using that many buttons on the back of the controller definitely takes some adjustment. You have to train new muscle memory, and since it requires
dexterity with more fingers, they’re not for everyone.

These premium features come at a steep cost, too. The Elite Series 2 is normally priced at $179.99, and even though it occasionally drops to $139.99, it’s still
more than twice as expensive as a regular Xbox controller. You have to really want its extra features and user customization, and if you’re not using its rear
paddles or the software adjustments for stick sensitivity, you’re not getting your money’s worth. (And if you want to customize the colors, you’re looking at
$209.99 for the Design Lab “Elite Package.”)

Microsoft also has a stripped-down Elite Series 2 “Core” version for $129.99, which is the same controller in white-and-black, red-and-black, or blue-and-black
finishes without the rear paddles, accessory charging case, or extra stick toppers and D-pad.
</item 35>

<item 36>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
If it's within your budget, we recommend the model with 16GB of RAM, which is $150 off at B&H photo. And if you upgrade to a model with the M3 Pro chip for an
even speedier experience — you'll get a $200 discount as it's down to $2,199 at B&H Photo. We gave the new M3 MacBook Pros an appreciative review and named them
the best option for creatives in our buyer’s guide.

Read our review of the new MacBook Pros with the M3 chip

MacBook Air (15-inch, 2023, M2)

The 15-inch MacBook Air arrived in June and added a little more screen real estate to an already great machine. It’s down to $1,049 for Black Friday at Amazon
and Best Buy. That’s the same as the all-time low it’s hit a few times these past couple of months. It's $200 off at B&H Photo.
</item 36>

<item 37>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
There were still a few during the event, but four-year-old non-proprietary chips are no longer the main point of comparison. Enough time and upgrades have
elapsed since the M1 arrived. In fact, this Friday marks three years since it was announced. Apple again,

Rendering speeds are now up to 2.5x faster than on the M1 family of chips. The CPU performance cores and efficiency cores are 30 percent and 50 percent faster
than those in M1, respectively, and the Neural Engine is 60 percent faster than the Neural Engine in the M1 family of chips.

It’s worth pointing out here that Apple’s chip numbering system isn’t as straight forward as it seems at first blush. For instance, while the M3 represents an
advance over the M2, you can still expect to see, say, the M2 Ultra to outperform the M3. Pros, Maxes and Ultras are progressively larger versions of their
baseline chip, containing more CPU, GPU and neural engine cores.
</item 37>

<item 38>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
If you don’t want to change out batteries, we recommend this $44.99 8BitDo dual controller charging dock, which includes two rechargeable battery packs, enough
for two controllers.

Microsoft’s Xbox Elite Series 2 builds on the excellent foundation of Microsoft’s Xbox controller with features that enthusiast gamers may appreciate. It
features swappable stick caps and directional pads, adjustable tension for its analog sticks, and customizable back paddles. It also ships in a nice zip-up
case. If you want more buttons and tweakable settings in a controller, this might be worth its $178.99 price. This model is compatible with Xbox and PC.

If you don’t need all of the extra accessories that come with the Elite Series 2, Microsoft makes a cheaper Elite Series 2 Core. If you decide later on that you
want the paddles, zip-up case, and swappable sticks, you can buy this third-party kit on Amazon for $22.99.
</item 38>

<item 39>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
But it differs by having a larger, 15.3-inch notched screen with 2880 x 1864 resolution, six speakers instead of four, a 10-core GPU that costs extra on the
13-inch, and a higher starting price of $1,299. Bumping up to a larger, faster 512GB of storage will run you $1,499.

Surprisingly, the 15-inch M2 Air started receiving some discounts even before it shipped, which let early adopters save between $50 and $100. As of right now,
you can get it $300 off by ordering it at Amazon or Best Buy, where it’s currently selling for $999. The expanded 512GB model is also $300 off at Best Buy,
selling for $1,199.

The best MacBook Pro deals

The MacBook Pro line is once again in a transitional phase.
</item 39>

<item 40>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Around that, you’ll see a series of small screws that signal the company’s newfound push into repairability spurred on by the broader call for right to repair
legislation. There is also a heat vent on either side.

The Pros are a good bit thicker than the Air. The 14- and 16-inch are 0.61 and 0.66 inches tall, respectively, versus the 15-inch Air’s 0.45 inches. This is
due, in no small part to the Pros’ inclusion of a fan and airflow system. You’re unlikely to trigger the fan during most everyday operations, but more complex
tasks like 3D rendering require a lot of compute power, so it’s there when you need it. Meanwhile, the 14-inch Pro (3.4 pounds) weighs just a hair more than the
15-inch Air (3.3 pounds). At 4.7/4.8 pounds (for the M3 Pro and Max), there’s a pronounced increase with the 16-inch Pro.
</item 40>

<item 41>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The best MacBook Pro deals

The MacBook Pro line is once again in a transitional phase. Apple announced Macs using a new M3 processor at its “Scary Fast” event the night before Halloween,
including a new 14-inch MacBook Pro that replaces the 13-inch M2 model. That means Touch Bar Macs are finally dead, but some of those outgoing M2 models are
still available for now. You’ll find any deals on them further down, but first, let’s focus on the new M3 generation.

M3 and M3 Pro MacBook Pro

The new entry point into the MacBook Pro world is a MagSafe-equipped MacBook Pro that uses the existing 14-inch design and slightly pares it down. The 14-inch
M3 MacBook Pro has the same 3024 x 1964 resolution display and 120Hz refresh rate as its pricier siblings, and in addition to a MagSafe charging port, it has an
SD card slot and HDMI port.
</item 41>

<item 42>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
M2 Pro MacBook Pro

As for the 14- and 16-inch MacBook Pros from early 2023 with M2 Pro / Max processors, they’re still more than capable — they may even be a better buy than the
new models if you can find them at a steep discount.

For example, the base 14-inch MacBook Pro with an M2 Pro chip, a 512GB SSD, and 16GB of RAM is selling for $1,629 ($370 off) at Amazon, which is a new low price
that may not last very long. However, the 14-inch model with 1TB of storage, a 12-core M2 Pro CPU, and 19 GPU cores is down to $1,999 (a steep $500 off) at B&H
Photo. Now we’re talking!

Sadly, the situation isn’t quite as good for the 16-inch MacBook Pro with the M2 Pro.
</item 42>

<item 43>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Read our review of the new MacBook Pros with the M3 chip

MacBook Air (15-inch, 2023, M2)

The 15-inch MacBook Air arrived in June and added a little more screen real estate to an already great machine. It’s down to $1,049 for Cyber Monday at Amazon
and Best Buy. That’s the same as the all-time low it’s hit a few times these past couple of months. In addition, it's $200 off at B&H Photo. We gave it a 96 in
our review and liked how the bigger screen let you get the most out of the M2 processor.

Now that the M3 MacBook Pros have arrived, we’re guessing Apple will come out with M3-enabled Air models in 2024. Still the M2 has plenty of processing power
and will serve you well as both a casual machine for playing games and watching shows, but can also hold its own with productivity tasks.
</item 43>

<item 44>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Security researchers found that the feature, introduced in iOS 14, was not working as intended.

$400 million security acquisition: At a time when the tech industry in Israel is disrupted due to political events, Palo Alto Networks is acquiring Israeli tech
company Dig Security for an estimated $400 million. This acquisition will bolster Palo Alto’s cloud security-focused Prisma business.

I guess we gotta pay up: Paying off hackers in the event of a ransomware attack is pretty common practice, but it comes with a ton of pitfalls: You are trusting
anonymous criminals to do what they promised, and you may potentially be violating U.S. sanctions laws along the way.

What’s brewing on the silicon farm?

Apple’s “Scary Fast” October event saw the announcement of their new M3 chip lineup that includes M3, M3 Pro, and M3 Max. These chips, which were the highlight
of the event, will be integrated into the new 24-inch iMac and the new MacBook Pros.
</item 44>

<item 45>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
In fact, it shouldn’t go unremarked upon that the arrival of the new 14-inch signaled the merciful end to that particular technology, as the last Touch Bar Mac
— the 13-inch Pro — was replaced by the new 14-inch model.

Design

I would say, more than anything, the thing I miss moving from the MacBook Pro to the Air is the ports. True story: At last year’s CES, I had to locate an Apple
Store in the Venetian because my external SD reader failed (I won’t say which TechCrunch staff member laughed at me in that predicament, but they know who they
are). I understand that an SD reader is kind of a niche need in these days of everyone shooting everything on their, so I can at least understand Apple’s
justification for keeping it to the Pro system (the new iMac doesn’t have one, either).

Ports are a different story. More ports is better. It’s simple math. People can’t get enough of the things.
</item 45>

<item 46>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Unless demand drops, Kuo said supply may remain tight until early 2024.

MacBook sales have waned this year, mainly due to "the limited M2 computing power upgrade," Kuo wrote on X. That might be a reason why Apple is willing to start
shipping M3 MacBook Pros now, even if supply is constrained. Announcing new models just a few days before reporting quarterly earnings could help give investors
confidence in the company (recent increases of Apple TV+, Apple Arcade and Apple News+ prices could play into that too).

If M3-powered models don't lead to a boost in sales, though, Kuo suggests it's more likely that a MacBook Pro with a new design will arrive in 2025.
Furthermore, Apple may try to beef up the division with a more budget-friendly MacBook that has an annual sales target of between 8 million and 10 million.

USB-C accessories

Rumors also point to Apple unveiling more USB-C accessories as it shifts away from the Lightning port.
</item 46>

<item 47>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
He found the iMac to be lacking and not necessarily worth the upgrade from the 2021 model, excepting the M3 chip, which brings “impressive” performance gains
over the already-powerful M1. As for the M3 Max MacBook Pro, Brian reports that, at $2,500 (plus some pricey add-ons), it successfully splits the difference
between the Mac Studio and MacBook Air.

Mozilla bets on a decentralized future: Sarah spoke with Mozilla senior director of content Carolyn O’Hara, who outlined Mozilla’s strategy where it concerns
the “fediverse” — a collection of decentralized social networking applications, like Mastodon, that communicate with one another over the ActivityPub protocol.
The idea, O’Hara said, is to rethink social networking from the ground up.
</item 47>

<item 48>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
That said, if you plan on going with a higher-spec configuration than that, you’ll likely want to spring for the M3 Pro model instead (see below).

The 14- and 16-inch MacBook Pros for late 2023 are another round of spec-bump models, much like their previous 2022 incarnations. Now starting with the M3 Pro
chip (or the speedier M3 Max) and 18GB of base RAM instead of 16GB, the new models remain targeted at creatives doing content work like video editing, photo
processing, and other graphical work. Like their predecessors and the M1 Pro generation before that, they offer MagSafe charging, three USB-C / Thunderbolt 4
ports, HDMI-out, and a full-size SD card slot, with prices starting at $1,999 for the 14-inch and $2,499 for the 16-inch.
</item 48>

<item 49>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
You can see a pattern emerging. The M3 Max outperforms the M3 on everything (no surprise there) and the M2 Ultra on several single-core tests, while often
coming within spitting distance with some of the multi-core tests.

With GeekBench 6 Metal, which tests GPU performance during complex tasks, the M3 Max scored an average of 153273. That’s a nice increase over the M2 Max’s
131883 average, while still getting trounced by the M2 Ultra’s 208584. AMD’s cards still best even the top-performing Apple chips by a good margin, with the
Radeon RX 6900XT scoring 242924.

Relative to its own family of chips, the M3 Max is doing impressive things, given that the M2 Ultra tops out at a 24-core CPU, 76-core GPU and 32-core neural
engine. The Mac Studio’s large body and airflow system are also much more equipped to dissipate heat, when compared to the MacBook Pro’s compact profile.
</item 49>

<item 50>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
Apple sells MacBooks equipped with its own M-series chips in a wide range of sizes and price points. The offerings start with the 13-inch MacBook Air from 2020
at $999 and go all the way up to the latest 16-inch MacBook Pro starting at $2,499. But finding a deal on a current Mac with an M1, M2, or even the new M3 chip
— as well as the higher-end M3 Pro and M3 Max — is actually not that difficult.

While Macs may not experience perpetual discounts, it’s not uncommon to see various current models discounted by as much as $400. Alternatively, purchasing
refurbished options directly from Apple is another way to save money without as much waiting for the changing winds of deals to blow your way. Apple’s
refurbished store provides a one-year warranty on all products and generally offers discounts of up to 15 to 20 percent off the price of a new unit.
</item 50>
=== END ITEM id=33956770f04eee60 ===
