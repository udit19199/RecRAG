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

=== ITEM id=4b54249cda1d09c9 ===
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
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It does have the same M2 chip as the 13-inch MacBook Air (our top pick in our Best MacBooks guide), but it still comes with the same 13.3-inch display, 720p
webcam, and two Thunderbolt USB-C ports. Performance is great, and there's reliable battery life, but we don't suggest it for processor-intensive workloads.

MacBook Air Photograph: Apple

The 15-inch MacBook Air (8/10, WIRED Recommends) is the first large-screen option within the Air family. It packs all the same features as the 13-inch MacBook
Air including a redesigned chassis, 1080p webcam, and M2 chip—while still maintaining a lightweight and thin design. It's an excellent option for those who
spend all day working off a laptop and don't want to plug into an external monitor.

This is our favorite external keyboard in our guide to Best MacBook Accessories. It's a great option if you're a fan of the Magic Keyboard and are looking to
fully replicate your MacBook setup.
</item 1>

<item 2>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
M2 MacBook Air

As for the newer, fancier 13-inch MacBook Air with M2, the base model with 256GB of storage and an eight-core GPU recently got a price drop. Along with
introducing a 15-inch M2 Air, Apple announced during this year’s WWDC that the 13-inch model now starts at $1,099 instead of $1,199. As for deals, the 13-incher
is currently selling for $899 ($200 off) at B&H Photo, Additionally, Best Buy and B&H Photo are offering an equal diacount on the upgraded configuration, which
can be had with a 512GB SSD and 10-core GPU for $1,199 ($200 off).

The M2 MacBook Air is a super slim and light laptop with a 1080p webcam that’s actually usable as well as a handy magnetic charger that frees up one of its
precious two USB-C ports.
</item 2>

<item 3>
The deal roundups highlight discounted tech across Black Friday and October Prime Day: Samsung’s 1TB T9 portable SSD is $110; microSD cards start at $11,
including Samsung Pro Plus, Evo Select and Pro Ultimate models; and DJI’s Osmo Action 3 Creator Combo is $319. Other deals include gaming mice and controllers,
SSDs, chargers, headsets, smartwatches, monitors, cameras, laptops and tablets. Picks praised for performance include the MacBook
</item 3>

<item 4>
WIRED’s 2023 deal guides tracked and tested Black Friday/Cyber Monday and Prime Day discounts on Apple devices and accessories, updating offers through November
27. Coverage included iPads, MacBooks (including M3 models), Apple Watches, AirPods/Beats, chargers, cases, keyboards, monitors, hubs, stands and mounts.
Featured picks ranged from the affordable iPad and 5K Studio Display to AirTags, Zagg privacy protectors, Nomad cables and Ot
</item 4>

<item 5>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It also has cherry MX Red switches (that don’t get too loud), a two-port USB-C hub, and a high-quality all-metal build.

Photograph: Keychron

This is WIRED reviews editor Julian Chokkattu's current daily keyboard. You can use it wired or wirelessly via Bluetooth and it comes in several colors and
switches to pick from (it’s also RGB-backlit). The red switches aren’t very loud but are still clicky, and there’s a great knob for volume control. It’s
hot-swappable too, so you can change the switches whenever you’d like.

If you prefer low-profile keys, the K3 Pro is a solid choice. The keys have a tactile click, RGB lighting, and you’ll get around four to five days of battery
life (with the ability to charge it via the USB-C charging port). You’ll also get support for Via too, if you want additional software customization.
</item 5>

<item 6>
Engadget’s Nov. 19, 2023 Black Friday roundup notes an Apple tablet’s front camera has moved to the landscape edge, improving video calls, but it still supports
only the first-generation Apple Pencil. Apple’s M2 Mac mini is discounted to $500 for 256GB at Best Buy and $690 for 512GB at Amazon with a clippable coupon.
Despite an expected M3 upgrade, the current model remains a speedy macOS desktop; Engadget rated it 86
</item 6>

<item 7>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
GPU updates were the centerpiece of the news for several reasons. One is a feature the company calls Dynamic Caching. Apple writes,

With Dynamic Caching, only the exact amount of memory needed is used for each task. This is an industry first, transparent to developers, and the cornerstone of
the new GPU architecture. It dramatically increases the average utilization of the GPU, which significantly increases performance for the most demanding pro
apps and games.

More simply put, the idea is allocating just the right amount of local memory to a given task. It’s something Apple has been working on for a while. The other
two additions should be more familiar for anyone who’s spent time behind a game controller. The first is ray tracing, a feature designed to bring added realism
to the gaming experience, though more accurate depictions of lighting and reflections.

That feature is now hardware-accelerated, along with mesh shading. The triangle computer shader makes processing complex geometrical images more efficient.
</item 7>

<item 8>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
You can, of course, spec them up the wazoo if you’re willing to pay more, as exhibited by the review unit Apple sent us of the 16-inch model, which cost an
eye-watering $7,199.

While these models are still quite new, versions that actual humans buy have begun receiving discounts. The 14-inch MacBook Pro in its base configuration with
the M3 Pro (11-core CPU / 14-core GPU), 18GB of RAM, and 512GB SSD is currently on sale for $1,749 ($250 off) at B&H Photo. A similar version with 1TB of
storage and a 12-core / 18-core M3 Pro is down to $2,149 (also $250 off) at B&H Photo. As for the base 16-inch MacBook Pro with the M3 Pro (12-core CPU /
18-core GPU), 18GB of RAM, and a 512GB SSD, it’s selling for $2,249 ($250 off) at Amazon and B&H Photo.
</item 8>

<item 9>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
There were still a few during the event, but four-year-old non-proprietary chips are no longer the main point of comparison. Enough time and upgrades have
elapsed since the M1 arrived. In fact, this Friday marks three years since it was announced. Apple again,

Rendering speeds are now up to 2.5x faster than on the M1 family of chips. The CPU performance cores and efficiency cores are 30 percent and 50 percent faster
than those in M1, respectively, and the Neural Engine is 60 percent faster than the Neural Engine in the M1 family of chips.

It’s worth pointing out here that Apple’s chip numbering system isn’t as straight forward as it seems at first blush. For instance, while the M3 represents an
advance over the M2, you can still expect to see, say, the M2 Ultra to outperform the M3. Pros, Maxes and Ultras are progressively larger versions of their
baseline chip, containing more CPU, GPU and neural engine cores.
</item 9>

<item 10>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It doesn't pack as many ports as the version with the M2 Pro, but you'll still get two Thunderbolt 4 USB-C ports, two USB-A, an HDMI, a 10-gigabit Ethernet
connection, and a 3.5-mm headphone jack. It's dipped this low a few times before, but it's still a great deal.

This is our favorite external keyboard in our Best MacBook Accessories guide, especially if you're a fan of the Magic Keyboard on your MacBook and are looking
to fully replicate your setup. This one comes with a Touch ID button, which you can use to log in, authenticate for purchases, and download apps. It also has
the same function row keys as the M-series MacBooks, including playback buttons, a Mission Control Key, and a dedicated Do Not Disturb button.

With the ability to flex the stand up to 22 inches high, you can adjust this laptop stand depending on your setup—whether you’re using an external monitor or
working solely off a MacBook.
</item 10>

<item 11>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
Writer Jaina Grey has had one of these for years and despite frequently losing (and finding) it, it’s an everyday carry item for her and really helps turn your
iPad into a portable workstation.

Jump to a Topic: iPads, MacBooks, Apple Watches, Beats and AirPods, Chargers, Cases and Accessories.

MacBook and Accessory Deals

Read our Best MacBook guide for more.

MacBook Pro Photograph: Apple

It's been less than a month since Apple released this MacBook Pro and it's already on sale. This M3 version replaces the 13-inch MacBook Pro, which Apple no
longer sells through its stores. It packs the same mini LED screen, 120-Hz refresh rate, brighter display, and 1080p webcam as the high-end versions. You'll
also get an HDMI, two USB-C ports with Thunderbolt 4, an SD card slot, a high-impedance headphone jack, and a MagSafe charging port.
</item 11>

<item 12>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It packs a 10.9-inch LCD screen, a USB-C port, slim bezels, Touch ID built into the top power button, and the same M1 processor as the 2020 MacBook Air. It also
has support for both the second-generation Apple Pencil, Smart Keyboard Cover, and Magic Keyboard Cover. It dipped lower to $460 in July, but we still think
this is a solid deal.

iPad Pro Photograph: Apple

Apple's iPad Pro tablet (7/10, WIRED Review) packs incremental upgrades compared to its predecessor, but it's the best option if you want the ultimate iPad. The
large, 12.9-inch LCD screen comes equipped with ProMotion (which offers a 120-Hz screen refresh rate for smoother scrolling), Face ID, four speakers for better
sound quality, and more microphones to pick up your voice more clearly.
</item 12>

<item 13>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
You can get all of those in a $59.99 accessories pack, which turns the Elite Series 2 Core back into a standard Elite Series 2, but that sets you back $10 more
than just going for the Elite Series 2 to start with.

You must also be aware that the Elite has a bit of a reputation for lackluster quality control, with horror stories from users about going through multiple
replacements under warranty. Microsoft extended the controller’s warranty from 90 days to a year in late 2020 to help address concerns, but buying an Elite
Series 2 may still feel like a slightly risky proposition. However, when you nail that perfect sequence — switching to your pistol and landing a headshot with a
quick pop-pop of the hair trigger while your thumbs stay firmly planted on the sticks — it can feel worth it.
</item 13>

<item 14>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
They're all included in our guide to the Best Laptops.

Apple's brand-new M3 chips are available in three different MacBook tiers—the M3, M3 Pro, and M3 Max (9/10, WIRED Recommends). They're all included in our guide
to the Best Laptops. The M3 Pro falls in the middle as far as processing power and speed goes, but it's still blazing fast. We recommend that you opt for the
Pro if you’re a serious productivity user or content creator. This deal matches the best price we've seen so far.

MacBook Air Photograph: Apple

The MacBook Air (7/10, WIRED Recommends) packs a modern design complete with a MagSafe connector so the laptop won't fly off if you accidentally trip on the
cable. Thanks to the M2 chip, it also delivers plenty of power for everyday tasks, solid battery life, and a 1080p webcam.
</item 14>

<item 15>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
Apple sells MacBooks equipped with its own M-series chips in a wide range of sizes and price points. The offerings start with the 13-inch MacBook Air from 2020
at $999 and go all the way up to the latest 16-inch MacBook Pro starting at $2,499. But finding a deal on a current Mac with an M1, M2, or even the new M3 chip
— as well as the higher-end M3 Pro and M3 Max — is actually not that difficult.

While Macs may not experience perpetual discounts, it’s not uncommon to see various current models discounted by as much as $400. Alternatively, purchasing
refurbished options directly from Apple is another way to save money without as much waiting for the changing winds of deals to blow your way. Apple’s
refurbished store provides a one-year warranty on all products and generally offers discounts of up to 15 to 20 percent off the price of a new unit.
</item 15>

<item 16>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
That’s a nice bump over the M3 iMac’s 3024/11810. In our Mac Studio review, the M2 Ultra got 2819 single and 21507 multi-core. Taking a step back in time to
Geekbench 5 (which we’ve been running on M-series systems from the outset), the M3 Max gets a single-core score of 2323 and 23190 on the multi-core. That’s a
big performance increase over the M3 iMac’s 2191/10619 and the M2 Max 14-inch Pro‘s 1952/15249.

The M3 Max powering our Pro sports 16 CPU cores — that’s 12 performance and 4 efficiency — while the GPU packs in a whopping 40 cores. On Cinebench 2024, it
scored 142 for single-core and 1693 with the multi-core, compared to the M3 Max’s 138/617. You can see a pattern emerging.
</item 16>

<item 17>
WIRED’s 2023 Black Friday picks included the 13-inch M2 MacBook Air at $899, a price it often reaches; Apple was rumored to launch M3 Air models the following
year. The 15-inch M2 Air, praised for its large display, 1080p webcam, performance, and roughly 10-hour battery life, was $1,449 ($250 off); 16 GB RAM was
recommended if affordable. The M1 MacBook Air remained a strong, travel-friendly
</item 17>

<item 18>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
But it differs by having a larger, 15.3-inch notched screen with 2880 x 1864 resolution, six speakers instead of four, a 10-core GPU that costs extra on the
13-inch, and a higher starting price of $1,299. Bumping up to a larger, faster 512GB of storage will run you $1,499.

Surprisingly, the 15-inch M2 Air started receiving some discounts even before it shipped, which let early adopters save between $50 and $100. As of right now,
you can get it $300 off by ordering it at Amazon or Best Buy, where it’s currently selling for $999. The expanded 512GB model is also $300 off at Best Buy,
selling for $1,199.

The best MacBook Pro deals

The MacBook Pro line is once again in a transitional phase.
</item 18>

<item 19>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
It has only been a year since the most recent iPad Pro debuted. Other than a few small tweaks, Apple only really swapped in the M2 in place of the M1. The next
iPad Pro will probably need more changes to make it more palatable for anyone who picked up the previous two models, which means Apple might need more time to
get it ready. If that's the case, the company might be content to give the iPad Pro a spec bump for the time being.

Other iPads could also get a refresh at the event, just in time for the holidays. We won't have to wait too long to find out either way. We'll have full
coverage of everything you need to know from the Scary Fast event at Engadget, so while you're waiting for Halloween trick-or-treaters to show up, slip into
your jammies, grab a mug of cocoa and join us on Monday evening.
</item 19>

<item 20>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Back in April 2021, the company finally started bumping its webcams from 720p to 1080p. It was a long-awaited refresh for a company that puts so much emphasis
on its mobile imaging. The new hardware was coupled with improvements brought on by the M1’s on-board digital signal processing. While the camera hardware has
remained the same since, updates to the chips have further tweaked picture quality. As it stands now, the webcam is totally fine, and the addition of portrait
and studio lighting modes further improve its. Portrait mode does still have some trouble with edges. I wear over-ear headphones while podcasting, and it hasn’t
quit figured out what to do with the gap between the band and my head.

Frankly, however, Apple’s biggest enemy here is itself. Continuity Camera is a game changer for many. The system lets a mounted iPhone take over webcam duties,
and there’s really no comparing the two. I never go on a trip without the Belkin MagSafe camera mount.
</item 20>

<item 21>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The front-facing camera is now on the landscape edge, which is much more convenient for video calls, though the tablet (for some reason) still only works with
the first generation Apple Pencil.

Apple M2 Mac Mini

Apple's M2-powered Mac Mini desktops are also discounted for Black Friday: The 256GB model has dropped to $500 at Best Buy, while the 512GB model is on sale for
$690 at Amazon with a clippable coupon. Though we expect an upgrade to the new M3 chip at some point over the next year, the current model is still a great
option if you want a speedy desktop that runs macOS. It earned a score of 86 in our review, and it has a headphone jack, a Gigabit Ethernet port, two USB-A
connectors, two Thunderbolt 4 USB-Cs and an HDMI 2.0 port.
</item 21>

<item 22>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
If you don’t want to change out batteries, we recommend this $44.99 8BitDo dual controller charging dock, which includes two rechargeable battery packs, enough
for two controllers.

Microsoft’s Xbox Elite Series 2 builds on the excellent foundation of Microsoft’s Xbox controller with features that enthusiast gamers may appreciate. It
features swappable stick caps and directional pads, adjustable tension for its analog sticks, and customizable back paddles. It also ships in a nice zip-up
case. If you want more buttons and tweakable settings in a controller, this might be worth its $178.99 price. This model is compatible with Xbox and PC.

If you don’t need all of the extra accessories that come with the Elite Series 2, Microsoft makes a cheaper Elite Series 2 Core. If you decide later on that you
want the paddles, zip-up case, and swappable sticks, you can buy this third-party kit on Amazon for $22.99.
</item 22>

<item 23>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
That said, if you plan on going with a higher-spec configuration than that, you’ll likely want to spring for the M3 Pro model instead (see below).

The 14- and 16-inch MacBook Pros for late 2023 are another round of spec-bump models, much like their previous 2022 incarnations. Now starting with the M3 Pro
chip (or the speedier M3 Max) and 18GB of base RAM instead of 16GB, the new models remain targeted at creatives doing content work like video editing, photo
processing, and other graphical work. Like their predecessors and the M1 Pro generation before that, they offer MagSafe charging, three USB-C / Thunderbolt 4
ports, HDMI-out, and a full-size SD card slot, with prices starting at $1,999 for the 14-inch and $2,499 for the 16-inch.
</item 23>

<item 24>
WIRED’s 2023 guide highlights tested Black Friday/Cyber Monday discounts on Apple devices and accessories, including iPads, MacBooks, Apple Watches, AirPods,
chargers and cases. Deals were checked against recent street prices and updated through November 27, including a new 14-inch M3 Pro MacBook Pro offer. Apple’s
own promotion offered up to $200 in store credit with select purchases; Amazon also bundled some Apple gift cards with promotional credit. Links may earn WIRED
</item 24>

<item 25>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Around that, you’ll see a series of small screws that signal the company’s newfound push into repairability spurred on by the broader call for right to repair
legislation. There is also a heat vent on either side.

The Pros are a good bit thicker than the Air. The 14- and 16-inch are 0.61 and 0.66 inches tall, respectively, versus the 15-inch Air’s 0.45 inches. This is
due, in no small part to the Pros’ inclusion of a fan and airflow system. You’re unlikely to trigger the fan during most everyday operations, but more complex
tasks like 3D rendering require a lot of compute power, so it’s there when you need it. Meanwhile, the 14-inch Pro (3.4 pounds) weighs just a hair more than the
15-inch Air (3.3 pounds). At 4.7/4.8 pounds (for the M3 Pro and Max), there’s a pronounced increase with the 16-inch Pro.
</item 25>

<item 26>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
He found the iMac to be lacking and not necessarily worth the upgrade from the 2021 model, excepting the M3 chip, which brings “impressive” performance gains
over the already-powerful M1. As for the M3 Max MacBook Pro, Brian reports that, at $2,500 (plus some pricey add-ons), it successfully splits the difference
between the Mac Studio and MacBook Air.

Mozilla bets on a decentralized future: Sarah spoke with Mozilla senior director of content Carolyn O’Hara, who outlined Mozilla’s strategy where it concerns
the “fediverse” — a collection of decentralized social networking applications, like Mastodon, that communicate with one another over the ActivityPub protocol.
The idea, O’Hara said, is to rethink social networking from the ground up.
</item 26>

<item 27>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
I will say, however, that I have so far only triggered the fan during benchmarking. The Cinebench test was run with the system in high-power mode, a setting
that prioritizes performance over battery life. Low-power mode, naturally, does the inverse, while automatic (the default setting) does its best to split the
difference.

And Finally

Honestly, though, the battery might be the most exceptional bit here. The first thing I did upon receiving the system (after setup and charging) was a video
rundown — far and away the most lengthy part of testing. I looped a single movie (Bill & Ted Face the Music, for the record) in Apple TV, with brightness and
volume at their default settings. I kicked it off at 4:45PM on Tuesday, and it ran until 7:30 the following evening. That’s a runtime of 26 hours, 45 minutes.
This thing is going to get you through your next flight, no problem.
</item 27>

<item 28>
WIRED’s 2023 Prime Day Apple deals included a magnetic, USB-C Mobile Pixels portable monitor with a 13-inch display; a versatile laptop stand for bed or couch
use; the Twelve South StayGo Mini USB-C hub, compatible with iPads and MacBooks; and a lightweight tablet stand featured in WIRED guides. A four-port USB-C
charger offering 100 watts per port was also discounted. The second-generation Apple Watch SE offers health and fitness tracking, an S8 chip, Compass
</item 28>

<item 29>
Engadget’s 2023 Cyber Monday roundup highlighted discounts on Apple devices, including newer M3 MacBook Pro and Apple Watch Series 9 models, plus AirPods and
iPads. A budget MacBook pick was available for $750 at Amazon and Best Buy, matching its October Prime Day low. Shoppers buying an Apple gift card worth at
least $100 could receive $15 in Amazon credit with code APPLET5USA. Most deals were still live but expected to expire soon.
</item 29>

<item 30>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
This thing is a beast — in pretty much every sense. It’s a big, heavy, powerful system, with a bright display, massive battery life and impressive power under
the hood. After opening the box, I immediately ported all the contents over from the 15-inch Air I’ve been using daily for several months now, but still, the
16-inch MacBook Pro feels like a different species.

Each has their place. I’m hopping on another cross-country flight tomorrow, and I’m planning to leave the 16-inch Pro at home. This is due partially to an
ongoing back injury, but frankly, for as good as the Pro’s battery life is (very good, for the record), the Air is a much better travel companion. It’s thin,
it’s light, it has more than enough processing power for 95% of the things 95% of people need, and it won’t wrestle you for the arm rest.
</item 30>

<item 31>
Engadget’s 2023 Prime Day and holiday roundups featured Apple and Samsung discounts: Galaxy Watch 6 at $270, iPad mini at $400, M1 iPad Air at $500, AirPods and
Apple Watches from $179, and MacBooks, AirTags and accessories at reduced prices. Highlights included AirPods’ easy Apple pairing but no ANC, and watch features
like Double Tap. Separately, the ITC ruled Apple Watch Series 9 and Ultra 2 infringe
</item 31>

<item 32>
Engadget’s 2023 Apple Cyber Monday roundup highlights AirPods (2021): $10 below their usual price, with quick iPhone pairing, Adaptive EQ, comfortable fit and
water resistance, but no noise cancellation. Apple Watch Ultra 2 costs $739, with rugged adventure features and Double Tap; SE is $179, offering core fitness
tracking but no always-on display or some health sensors. Series 9 is $330, a $70 record-low discount, with Double Tap, faster on
</item 32>

<item 33>
Apple’s “Scary Fast” event on October 30 at 8 p.m. ET is expected to focus on Macs and new M3 chips, potentially including M3 Pro and M3 Max. Rumors point to
refreshed 14- and 16-inch MacBook Pros and an overdue 24-inch iMac; limited laptop supply could keep availability tight into early 2024. Apple may also unveil
USB-C Magic accessories. iPad updates are possible but uncertain, with an iPad Pro refresh perhaps
</item 33>

<item 34>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
If Microsoft lowers the price of the Xbox Series X, Microsoft could refund you the difference. Photo by Vjeran Pavic / The Verge

Now through January 31st, Microsoft will refund you the difference if it drops the price of a physical product purchased online from the Microsoft Store. The
same policy also applies if you find the product on sale at a lower price at a qualifying retailer, such as Amazon or Best Buy.

You can contact Microsoft’s Sales and Support team at 1-877-696-7786 to get a refund. If you purchase an item from a Microsoft Experience Center, you’ll have to
go back to that location with your receipt.

Newegg offers price matching on select items; these products are identified by the label “Price Match Guarantee” that appears in the price box on the right side
of the product page. This applies whether you find that lower price on Newegg or at what Newegg judges to be a major retailer.
</item 34>

<item 35>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Unless demand drops, Kuo said supply may remain tight until early 2024.

MacBook sales have waned this year, mainly due to "the limited M2 computing power upgrade," Kuo wrote on X. That might be a reason why Apple is willing to start
shipping M3 MacBook Pros now, even if supply is constrained. Announcing new models just a few days before reporting quarterly earnings could help give investors
confidence in the company (recent increases of Apple TV+, Apple Arcade and Apple News+ prices could play into that too).

If M3-powered models don't lead to a boost in sales, though, Kuo suggests it's more likely that a MacBook Pro with a new design will arrive in 2025.
Furthermore, Apple may try to beef up the division with a more budget-friendly MacBook that has an annual sales target of between 8 million and 10 million.

USB-C accessories

Rumors also point to Apple unveiling more USB-C accessories as it shifts away from the Lightning port.
</item 35>

<item 36>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
However, using that many buttons on the back of the controller definitely takes some adjustment. You have to train new muscle memory, and since it requires
dexterity with more fingers, they’re not for everyone.

These premium features come at a steep cost, too. The Elite Series 2 is normally priced at $179.99, and even though it occasionally drops to $139.99, it’s still
more than twice as expensive as a regular Xbox controller. You have to really want its extra features and user customization, and if you’re not using its rear
paddles or the software adjustments for stick sensitivity, you’re not getting your money’s worth. (And if you want to customize the colors, you’re looking at
$209.99 for the Design Lab “Elite Package.”)

Microsoft also has a stripped-down Elite Series 2 “Core” version for $129.99, which is the same controller in white-and-black, red-and-black, or blue-and-black
finishes without the rear paddles, accessory charging case, or extra stick toppers and D-pad.
</item 36>

<item 37>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
They carry a list price of $169 but often sell for closer to $150, so this is $10 off the usual. These non-Pro AirPods came out in 2021 and got a review score
of 88 from us. They pair quickly with iPhones and are a good complement to Siri’s helpfulness. They don’t have ANC however — you’ll need to go for the AirPods
Pro for that feature — but they do have Adaptive EQ which monitors and adapts sound in real time. The fit is comfortable and they’re water-resistant so they can
handle workouts or the weather.

MacBook Black Friday Day deals

MacBook Pro (14-inch, 2023, M3)

The base model, 14-inch MacBook Pro with the new M3 chip just came out in October but is already$150 off for Black Friday. After testing the new chip, we think
the base model with 8GB of RAM may quickly get bogged down.
</item 37>

<item 38>
WIRED’s October 2023 guide highlights Prime Big Deal Days discounts on Apple products, including iPads, Apple Watches, cases, and MagSafe accessories, with
deals from Amazon and other retailers. The October 11 update added offers on the Magic Keyboard, Studio Display, ESR wireless charger, desk mat, and AirTags.
The featured keyboard is basic but at its tracked lowest price; the 27-inch, 5K Studio Display earns WIRED’s recommendation for its sharp screen, camera
</item 38>

<item 39>
Black Friday discounts include Apple’s new 14-inch M3 MacBook Pro at $1,449 ($150 off), M3 Pro 14-inch at $1,799 and 16-inch at $2,299 (both $200 off), plus
Surface Pro 9 configurations from $1,000. MacBook deals: M1 Air $749.99, M2 Air 13-inch $899 and 15-inch $999; M3 Pro models up to $250 off. Older M2
</item 39>

<item 40>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The latter model also features an expanded port selection, from two USB-C ports to four. It’s almost like getting an M2 Pro-powered MacBook Pro 14 but in
desktop form. However, keep in mind that buying any Mac Mini means you have to provide your own mouse, keyboard, and monitor.

Right now, the base M2 Mac Mini is selling for a new all-time low of $479 ($120 off) at Amazon and B&H Photo, while the M2 Pro version is selling for a
respectable $1,149 ($150 off) at B&H Photo. The M2 Mac Mini remains a great value for a desktop computer, with the M2 Pro version functioning like a baby Mac
Studio for much less.

Related The best thing about my Mac Studio is its mustache
</item 40>

<item 41>
WIRED highlighted several Apple deals in 2023. October Prime Day brought the lowest tracked price for its favorite MacBook accessory keyboard, though the
discounted model lacked Touch ID and newer function-row keys. The 27-inch 5K Studio Display earned a 9/10 rating, with sharp visuals but no HDR. Black Friday
deals included a Mac mini with Thunderbolt 4, USB-A, HDMI, Ethernet, and headphone ports; a Magic Keyboard-style model with Touch ID and M-series function keys
</item 41>

<item 42>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
It’s simple math. People can’t get enough of the things. The Pro has three Thunderbolt 4/USB-C ports to the Air’s two. Also, for some reason, all of the ports
(save for the headphone jack) are all on the same side with the Air. Things can get crowded fast. Both systems have the latest MagSafe connector — though I’d
like to point out that despite being a bespoke charger, you’re able to top the laptops up faster via Thunderbolt. The other important addition on the Pro side
is an HDMI port, which is key for the aforementioned external display support.

From an industrial design perspective, not much has changed here from the 2021 model. Apple settled into a look it likes, balancing rounded edges with a flat,
almost boxy design that isn’t dissimilar from the iPhone in that respect. On top is the familiar reflective Apple logo, while “MacBook Pro” is etched into the
bottom.
</item 42>

<item 43>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
Its M2 processor didn’t kick-start a revolution like the M1 generation, but it’s a great performer for any user outside of more demanding creatives.

It does have some slight downsides, like slower storage in the base 256GB configuration and a notch cutout in its otherwise excellent screen. But even so, there
hasn’t been a more travel-friendly laptop offered by Apple since the days of the polarizing 12-inch MacBook, and this one’s good enough to be the No. 1 laptop
we now recommend in our buying guide.

The newer 15-inch MacBook Air with M2 is a lot like a blown-up 13-inch Air, and judging from our glowing review, there’s nothing wrong with that. Like its
smaller counterpart, it has an M2 chip, two Thunderbolt 4 / USB-C ports, MagSafe charging, and its base model comes with a 256GB SSD and 8GB of RAM.
</item 43>

<item 44>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
However, this version is fairly bare-bones—it doesn't come with a Touch ID button or the same function row keys as the M-series MacBooks (that model isn't on
sale, sadly). But it does come with the standard keys like playback controls, a Mission Control key, as well as a number pad. This is also the lowest price
we've tracked for this keyboard, so far.

Apple Studio Display Photograph: Apple

The Studio Display (9/10, WIRED Recommends) has a spacious 27-inch display that's perfect for juggling multiple apps at the same time and a 5K resolution that's
stunningly sharp (there's no HDR though, so colors look slightly more contrasty and saturated compared to the neutral tones on Apple's Pro Display XDR).
Although it's pricey, this is an excellent monitor for those who want a really accurate and sharp screen. Equipped with a 12-megapixel camera, along with
built-in mics and speakers, it's ideal for video calls too.
</item 44>

<item 45>
Apple’s 2023 holiday deals featured the 13-inch M2 MacBook Air for $929 at B&H Photo. Engadget recommended it for its speed, design, display and versatility,
but suggested waiting if you wanted a newer model, as M3 Airs were expected in 2024. The older M1 MacBook Air was $750 at Amazon and Best Buy—a budget pick
praised for its performance, screen and battery life.
</item 45>

<item 46>
Engadget’s 2023 Cyber Monday guide highlighted MacBook discounts: the new 14-inch M3 MacBook Pro was $150 off, with the 16GB version recommended over the base
8GB model; the M3 Pro configuration was $200 off at $2,199 from B&H. The 15-inch M2 MacBook Air was $1,049 at Amazon and Best Buy—an all-time-low price—or $200
off at B&H. Engadget praised its large display,
</item 46>

<item 47>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Apple has at least one more trick — or possibly a treat — up its sleeve this year. On October 30, the night before Halloween, the company is hosting another
event. This one is dubbed “Scary Fast,” which is a strong indicator that Apple will have some speedy new hardware to show off. Unusually, Apple is holding this
event in the evening. It starts at 8PM ET.

This year's iPhones and Apple Watches are out in the wild already, but Apple has a bunch of other product categories that it could focus on here. There's always
the chance that we might get iPad updates. But, if rumors are to be believed, Apple's focus during the Scary Fast event will be on Macs and a fresh batch of
chipsets to power them.

M3 chip

Apple won't be talking about speed advancements without having new hardware to discuss. That could all start with upgraded chipsets.
</item 47>

<item 48>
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
</item 48>

<item 49>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Check out our guide to iPads here.

MacBook Cyber Monday deals

MacBook Pro (14-inch, 2023, M3)

The base model, 14-inch MacBook Pro with the new M3 chip just came out in October but is $150 off for Cyber Monday. After testing the new chip, we think the
base model with 8GB of RAM may quickly get bogged down. If it's within your budget, we recommend the model with 16GB of RAM, which is $150 off at B&H photo. And
if you upgrade to a model with the M3 Pro chip for an even speedier experience — you'll get a $200 discount as it's down to $2,199 at B&H Photo. We gave the new
M3 MacBook Pros an appreciative review and named them the best option for creatives in our buyer’s guide.
</item 49>

<item 50>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The best MacBook Pro deals

The MacBook Pro line is once again in a transitional phase. Apple announced Macs using a new M3 processor at its “Scary Fast” event the night before Halloween,
including a new 14-inch MacBook Pro that replaces the 13-inch M2 model. That means Touch Bar Macs are finally dead, but some of those outgoing M2 models are
still available for now. You’ll find any deals on them further down, but first, let’s focus on the new M3 generation.

M3 and M3 Pro MacBook Pro

The new entry point into the MacBook Pro world is a MagSafe-equipped MacBook Pro that uses the existing 14-inch design and slightly pares it down. The 14-inch
M3 MacBook Pro has the same 3024 x 1964 resolution display and 120Hz refresh rate as its pricier siblings, and in addition to a MagSafe charging port, it has an
SD card slot and HDMI port.
</item 50>

<item 51>
TechCrunch calls the 16-inch M3 Max MacBook Pro a powerful “portable desktop”: its 16-core CPU, 40-core GPU, bright XDR display, extensive ports, support for
four external displays, and exceptional 26-hour-45-minute video battery test suit demanding professionals. The reviewed configuration costs $4,000 (up to
$7,200). It delivers impressive performance and improved gaming features, though the Mac Studio M2 Ultra remains stronger in some GPU and multicore
</item 51>

<item 52>
The 13-inch 2022 MacBook Air with M2 is $929 at B&H Photo and is Engadget’s top MacBook recommendation, praised for its speed, design, display and versatility
for work and play. Though M3 Air models may arrive in 2024, the M2 remains powerful. The article also mentions $200 off a larger-screen M2 Air, which scored 96
in review.
</item 52>

<item 53>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
This helps if you’re working on pro-level tasks like video editing but can’t spend the premium that Apple charges for its bigger Pro models.

The Razer Blade 14 earned an 8/10, WIRED Recommends award in our review. It has a gorgeous 16:10 display, plenty of USB ports, a full-size HDMI output, and an
Nvidia RTX 3080 Ti, with the option to upgrade to the 40-series, giving it plenty of power to tear through the toughest games. It's the laptop WIRED reviewer
Eric Ravenscraft used through Starfield's launch weekend; it has proven its worth already.

Photograph: Das Keyboard

You may have to click on “See More Buying Options” to see this deal. The Das Keyboard MacTigr pairs well with Apple's laptops and PCs. It has a dedicated Mac
layout, Cherry MX Red switches, a two-port USB-C hub, and a high-quality, all-metal build. It rarely goes on sale.
</item 53>

<item 54>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Both Kuo and Gurman have indicated that will be the case.

Gurman pointed out that the 13-inch, 14-inch and 16-inch MacBook Pro all currently have extended shipping times on Apple's web store. That's often an indicator
that the company is winding down the supply of existing products. Furthermore, Gurman reported that Apple has been testing M3 Max and M3 Pro MacBook Pro models.
Those could now be ready for prime time.

However, Kuo doesn't expect Apple to have a huge inventory of new MacBook Pro units to sell this year. He previously didn't anticipate that Apple would start
selling M3-powered laptops before the end of the year due to limited supply of between 400,000 and 500,000 units. Unless demand drops, Kuo said supply may
remain tight until early 2024.
</item 54>

<item 55>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Apple fans love a new color. In the case of the MacBook line, it could be attributable to the fact that there’s little variation in the laptops’ aluminum
design. The last few generations have traded almost exclusively in space gray and silver (dark and light gray, essentially). The new Airs opened this up a bit,
however, with the addition of starlight (a subtle light-gold) and midnight (a much darker gray). The space black is a nice addition. It gives off a nice glow
when the light hits it. The biggest thing here, however, is the fingerprint factor. The Airs I’ve tested were silver and starlight, so I can’t really speak to
this directly, but the midnight Air is a notorious fingerprint magnet. There are pages and pages of conversations about it on Reddit, including “tips” for a
fingerprint-free midnight Mac. Have you tried typing in gloves? Not easy.
</item 55>

<item 56>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Gurman suggests we'll see USB-C versions of the Magic Trackpad, Magic Mouse and Magic Keyboard at the event.

This makes a lot of sense. Apple ditched the Lightning port in all iPhone 15 models, while it started adopting USB-C on iPads several years back. The company
also recently unveiled an Apple Pencil that has a USB-C charging port. This change was prompted by European Union rules that require a standard charging port on
certain devices. Having the same port on all Apple devices and accessories will mean consumers have fewer types of cables to worry about.

iPad Pro

Nathan Ingraham / Engadget

While Gurman may have poured cold water on the idea, we can't disregard our hunch that we'll see at least one iPad at Apple's event. With the focus likely to be
on M3-powered products, the chances are that any new iPad will be of the Pro variety with one of those chips inside.
</item 56>

<item 57>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The Ultra, for example, is for all in intents and purposes, two Maxes stitched together. There are other factors at play as well, like the fact that Mac Studio
and Mac Pro do a better job with heat dissipation, while the MacBook Pros are more equipped than the fan-less Airs, which throttle performance more quickly due
to heat.

There are still a handful of ways, however, that even the baseline M3 will outperform the M2 Ultra. Two clear instances are ray tracing and mesh shading, which
were previously software-accelerated.

With Blackmagic Disk Speed, which measures SSD performance, the 16-inch Pro scored 6367 write and 5057 read speeds, vs. the Mac Studio’s 6648/5716. Running
Geekbench 6, the system scored 3149 on the single-core test and 21269 multi-core. That’s a nice bump over the M3 iMac’s 3024/11810.
</item 57>

<item 58>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
iMac

A new 24-inch iMac could make its debut at the Scary Fast event. Bloomberg's Mark Gurman reported that a fresh model is expected to arrive this month. He noted
that the iMac is in short supply at Apple retail stores, which is another sign that an upgrade is imminent.

The 24-inch iMac is well overdue for a refresh, and there have been rumblings for a while that an M3 variant was in the pipeline. The most recent model was an
M1-powered machine that arrived in April 2021. Making the leap to M3 — assuming that the new chip lineup is more capable than the M2 series — may make any new
iMac worth the upgrade for many users.

MacBook Pro

Devindra Hardawar/Engadget

There's a very good chance Apple will have at least one MacBook Pro refresh to show off at the event. Both Kuo and Gurman have indicated that will be the case.
</item 58>

<item 59>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
But if you want to buy new and you’re looking to save whatever you can, here are the best MacBook Air, MacBook Pro, and Mac Mini deals available right now.

A note about discounted Intel-based Macs At this point, we don’t recommend buying any older Intel-based Macs. Retailers may try to tempt you with very low
prices on leftover new or refurbished stock, but there’s a reason nobody wants them anymore. They’re completely outclassed by all the newer models, unless you
have some super-niche Windows Boot Camp needs — and even then, consider what Windows apps you really need and if they work with Parallels.

The best MacBook Air deals

M1 MacBook Air

The MacBook Air is Apple’s entry-level laptop. It’s best suited for typical productivity work, with a comfortable keyboard, an excellent trackpad, and all-day
battery life.
</item 59>

<item 60>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
Where the standard controller uses an unassuming plastic build, the Elite mixes higher-quality plastic with rubberized grips and bits of metal. Combine this
with its built-in rechargeable battery, and the Elite is noticeably heavier than its cheaper brethren. It also comes with a charging dock and zip-up case with
passthrough charging.

The Xbox Elite Series 2 is made from premium materials but has a nice, subdued aesthetic. The metal, dish-like D-pad is a small work of art. Sadly, however,
it’s a far cry from the best D-pad around. The four removable paddles on the rear sit beneath the trigger locks and charging dock pins.

As excellent as the fit and finish are, the key components that may give you a competitive edge are the hair-trigger locks and rear paddle buttons. In theory,
the hair trigger gets shots off faster when playing shooters, and the rear paddles allow you to jump, crouch, reload, etc., without taking your thumb off the
right stick for aiming.
</item 60>

<item 61>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The Max comes in both 14-core CPU/30-core GPU and 16-core CPU/40-core GPU flavors. Again, the one I am typing this on falls into the latter camp. That also
means 48GB of memory and 1TB of storage by default. It’s a $4,000 computer, as configured. If you want to bump the memory and storage up to 128GB and 8TB,
respectively, it comes to $7,200. That’s a pretty hefty increase from the base level 14- and 16-inch models, which run $1,600 and $2,500 to start.

Apple lowered the barrier of entry for the lowest end model, but — as ever — upgrades start to add up quickly. We’re talking about a real investment here for
you — or better yet, your company. It’s certainly a system that’s likely to last you a while.
</item 61>

<item 62>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
If it's within your budget, we recommend the model with 16GB of RAM, which is $150 off at B&H photo. And if you upgrade to a model with the M3 Pro chip for an
even speedier experience — you'll get a $200 discount as it's down to $2,199 at B&H Photo. We gave the new M3 MacBook Pros an appreciative review and named them
the best option for creatives in our buyer’s guide.

Read our review of the new MacBook Pros with the M3 chip

MacBook Air (15-inch, 2023, M2)

The 15-inch MacBook Air arrived in June and added a little more screen real estate to an already great machine. It’s down to $1,049 for Black Friday at Amazon
and Best Buy. That’s the same as the all-time low it’s hit a few times these past couple of months. It's $200 off at B&H Photo.
</item 62>

<item 63>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The redesigned M2 version of the MacBook Air has been with us for a bit — there’s now even a 15-inch M2 Air — but the 2020 version with an M1 processor and
fanless design remains in the lineup as the budget option. For many people, the M1 Air still ticks the right boxes when it comes to performance and price, even
if it’s long enough in the tooth to have been fully dethroned in our guide to the best laptops.

The base MacBook Air with the M1 chip comes with 8GB of RAM and 256GB of storage. It typically sells for $999, but Amazon and Best Buy are currently discounting
it to $749.99 ($250 off), matching its lowest price. The M1 Air may be a few years old now but it’s still hard to beat in terms of value — especially when it
comes to everyday performance and battery life.
</item 63>

<item 64>
Wired’s 2023 Apple Black Friday guide covered deals on iPads, MacBooks, Apple Watches, Beats and AirPods, chargers, cases, and accessories. Featured picks
included AirTags, Apple MagSafe cases, a Nomad/Peak Design mounting case, a privacy screen protector, and Lume Cube’s smartphone creator kit with light, tripod,
microphone, and mount. The guide noted that iPhone discounts mostly come through carrier promotions with plan or line requirements. Updated for Cyber Monday
with
</item 64>

<item 65>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Have you tried typing in gloves? Not easy.

Apple describes the new color in the most Apple way possible, “The finish features a breakthrough chemistry that forms an anodization seal to greatly reduce
fingerprints.” The company hasn’t perfected the wholly fingerprint-proof surface, but the new finish does an excellent job keeping things to a minimum.

Camera

Both new Pro models are built around Apple’s Liquid Retina XDR display. The 14-inch sports 3024 x 1964 pixels to the 16’s 3456 x 2234 pixels — both come out to
a pixel density of 254 ppi. The 15-inch Air, meanwhile, has a 224 ppi density. The 16-inch system’s display is largely unchanged from the 2021 model. It has a
1000 nit sustained brightness and 1600 nit peak with HDR (high dynamic range) content. For SDR (standard dynamic range) content, however, brightness has been
bumped up from a 500 to 600 nits max.
</item 65>

<item 66>
Black Friday deals include non-Pro AirPods (2021), $10 below their usual roughly $150 price. Reviewed at 88, they pair quickly with iPhones, offer Adaptive EQ,
a comfortable fit and water resistance, but lack ANC (available on AirPods Pro). The newly released 14-inch MacBook Pro with M3 is $150 off; reviewers warn its
base 8GB RAM may become limiting.
</item 66>

<item 67>
The article highlights Apple-accessory deals, including a compact USB-C hub with passthrough charging, USB-A, HDMI, and headphone ports. A MacBook dock supports
up to three displays, six USB 3.0 ports, Gigabit Ethernet, and up to 60-watt charging; it was at its lowest tracked price. Satechi’s 108W charger offers three
USB-C ports and flexible power sharing, while its 165W four-port GaN charger can power two MacBook Pros simultaneously
</item 67>

<item 68>
Engadget’s 2023 Black Friday roundup highlights early deals, with prices potentially dropping further but no guarantee; the list will be updated. Apple’s
9th-gen iPad (64GB) is a record-low $230 at Amazon and Target, offering a 10.2-inch screen and A13 chip but an older design and limited storage. Other deals
include the 10th-gen iPad for $399.99, Kindle Oasis for $199.99, and third-gen Echo Show 5
</item 68>

<item 69>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Microsoft Surface Pro 9

A configuration of Microsoft's Surface Pro 9 with an Intel Core i5-1235U processor, 16GB of RAM, a 256GB SSD and Microsoft's Surface Pro Keyboard is on sale for
$1,000 at Best Buy. That's $540 off Microsoft's list price. If you don't need the keyboard, a variant with a faster Core i7-1255U chip is down to a new low of
$1,097 at Amazon, Microsoft, B&H and other retailers. That's roughly $200 off the config's usual street price. Another Core i7 model with 512GB of storage is on
sale for $300 more.

In any event, the Surface Pro 9 tops our guide to the best 2-in-1 tablets. While its 12th-gen chip is about to be two generations old, this is still the device
to get if you want the functionality of a laptop in the slim, touch-enabled design of a tablet.
</item 69>

<item 70>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
However, you can also get a tricked-out M1 Max (10-core CPU / 32-core GPU) model with 64GB of RAM and 2TB of storage for $2,499 ($1,800 off) at B&H Photo. I
know that’s not exactly affordable, but that laptop once sold for $4,299 and still performs well in 2023.

The best Mac Mini deals

The latest Mac Mini comes in a base configuration with Apple’s M2 processor or in a more powerful configuration with the M2 Pro. It’s an excellent upgrade to
one of the most affordable yet performant desktop computers you can get (as long as gaming isn’t your priority). The M2 Mac Mini starts with 8GB of RAM and a
256GB SSD for $599, while the M2 Pro model features a superior processor plus gigabit ethernet, 16GB of RAM, and 512GB of storage for $1,299.

The latter model also features an expanded port selection, from two USB-C ports to four.
</item 70>

<item 71>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Apple MacBook Pro M3

Apple released its its new M3-powered MacBook Pros just before Halloween, but the new notebooks are already on sale at Amazon, B&H and Best Buy. The entry-level
14-inch variant with the base M3 chip, 8GB of memory and 512GB of storage is $1,449, or $150 off Apple's list price. We note in our review that the M3 chip may
quickly begin to push the limits of what 8GB of RAM can handle, though. If you can afford to step up to a model with more memory, note that a version with
Apple's M3 Pro chip and 18GB of RAM is also $200 off at $1,799. An M3 Pro version of the larger 16-inch Pro, meanwhile, is $200 off at $2,299.

Hulu Black Friday deal

Hulu’s Black Friday deal is a great one for anyone who has not subscribed to the ad-supported tier yet.
</item 71>

<item 72>
Engadget’s 2023 Black Friday and Cyber Monday guides highlighted Apple deals. The Mac mini M2 was $100 off at Amazon, B&H Photo, and Best Buy; its M2
performance earned an 86 review score, and a 512GB model was $699 at B&H. Apple TV 4K also had a modest, rare discount; Engadget rated it 94 for speed, its Siri
remote, easy navigation, and HDR/Dolby Vision support.
</item 72>

<item 73>
WIRED, Polygon, and Engadget’s 2023 deal coverage tracked Apple/Samsung holiday and Prime Day discounts across Macs, iPads, watches, AirPods, and accessories.
The $4,000 16-inch M3 Max MacBook Pro impressed with power, ports, four-display support, XDR screen, and 26h45 battery; M3 Pro suits creators, M3 offers value,
and M2 Airs suit everyday use. iPad deals included ninth-gen at $
</item 73>

<item 74>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Read our review of the new MacBook Pros with the M3 chip

MacBook Air (15-inch, 2023, M2)

The 15-inch MacBook Air arrived in June and added a little more screen real estate to an already great machine. It’s down to $1,049 for Cyber Monday at Amazon
and Best Buy. That’s the same as the all-time low it’s hit a few times these past couple of months. In addition, it's $200 off at B&H Photo. We gave it a 96 in
our review and liked how the bigger screen let you get the most out of the M2 processor.

Now that the M3 MacBook Pros have arrived, we’re guessing Apple will come out with M3-enabled Air models in 2024. Still the M2 has plenty of processing power
and will serve you well as both a casual machine for playing games and watching shows, but can also hold its own with productivity tasks.
</item 74>

<item 75>
OpenAI’s first developer conference introduced custom GPTs, new text-to-speech models, a DALL-E 3 API, and GPT-4 Turbo. TechCrunch found the M3 iMac
underwhelming as an upgrade, while the M3 Max MacBook Pro offered a costly middle ground between Mac Studio and MacBook Air. Other highlights: Mozilla’s
fediverse strategy; Ford shutting down tradespeople app VIIZR; Tim Cook confirming Apple’s generative-AI work; WeWork
</item 75>

<item 76>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
It's $200 off at B&H Photo. We gave it a 96 in our review and liked how the bigger screen let you get the most out of the M2 processor.

Now that the M3 MacBook Pros have arrived, we’re guessing Apple will come out with M3-enabled Air models in 2024. Still the M2 has plenty of processing power
and will serve you well as both a casual machine for playing games and watching shows, but can also hold its own with productivity tasks.

MacBook Air (13-inch, 2022, M2)

The M2-powered, 13-inch MacBook Air is on sale for $929 at B&H Photo. It’s our top recommendation for a MacBook and beat out all brands in our laptop guide. The
M2 chip is impressively fast and capable, the design is solid and the display is lovely. It’s more than capable for both work and play and should give you years
of dependable use.
</item 76>

<item 77>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
It rarely goes on sale.

This is our favorite external keyboard in our guide to Best MacBook Accessories. It's a great option if you're a fan of the Magic Keyboard and are looking to
fully replicate your MacBook setup. However, this version is fairly bare-bones—it doesn't come with a Touch ID button or the same function row keys as the
M-series MacBooks (that model isn't on sale, sadly). But it does come with the standard keys like playback controls, a Mission Control key, as well as a number
pad. This is also the lowest price we've tracked for this keyboard, so far.

The Studio Display (9/10, WIRED Recommends) has a spacious 27-inch display that's perfect for juggling multiple apps at the same time and a 5K resolution that's
stunningly sharp (there's no HDR though, so colors look slightly more contrasty and saturated compared to the neutral tones on Apple's Pro Display XDR).
</item 77>

<item 78>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
In fact, it shouldn’t go unremarked upon that the arrival of the new 14-inch signaled the merciful end to that particular technology, as the last Touch Bar Mac
— the 13-inch Pro — was replaced by the new 14-inch model.

Design

I would say, more than anything, the thing I miss moving from the MacBook Pro to the Air is the ports. True story: At last year’s CES, I had to locate an Apple
Store in the Venetian because my external SD reader failed (I won’t say which TechCrunch staff member laughed at me in that predicament, but they know who they
are). I understand that an SD reader is kind of a niche need in these days of everyone shooting everything on their, so I can at least understand Apple’s
justification for keeping it to the Pro system (the new iMac doesn’t have one, either).

Ports are a different story. More ports is better. It’s simple math. People can’t get enough of the things.
</item 78>

<item 79>
Engadget’s Nov. 19 Black Friday roundup highlights discounted Apple tablets and laptops. The iPad Air remains a strong choice for performance, battery life,
slim design and Apple Pencil 2 support, though a new M-series lineup was expected early next year. The 10th-gen iPad’s 64GB model is $349 at Amazon, Target and
Best Buy—$100 off, its lowest price—with a 10.9-inch display. Lenovo’s IdeaPad Flex 5i Chromebook
</item 79>

<item 80>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
However, it starts with just 8GB of RAM and lacks the third USB-C / Thunderbolt port found on the M3 Pro and M3 Max models (as well as Thunderbolt 4 speeds).

The M3 MacBook Pro may be a bit of an odd middle child in some ways, but it’s still a very good laptop — especially if you can get it on a deal that puts more
price distance between it and the M3 Pro version. We’ve already seen the base model with 512GB of storage on sale for $150 off during Black Friday and Cyber
Monday, and right now, it’s actually available for an even better $1,399 ($200 off) at Amazon, Best Buy, and B&H Photo. The 1TB configuration is also selling
for its all-time low of $1,599 ($200 off) at Best Buy and B&H Photo, while the configuration with base storage and 16GB of RAM is selling for $1,599 ($200 off)
at B&H Photo.
</item 80>

<item 81>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
It’s certainly a system that’s likely to last you a while. It’s true that Apple is currently on a one-year upgrade cycle for it first-party M-series chips, but
it’s genuinely tough to imagine and advanced as pronounced as the one it made from Intel to in-house silicon happening any time soon. There’s no such thing as a
future-proofed laptop, so the best you can hope for is one that will give you good mileage. That certainly applies here.

Along with building new chips, Apple has spent the last few years listening to consumers in a way it hadn’t for decades. That means finally updating the camera,
building a better keyboard (the class action settlement probably tipped the scales as well) and ditching the well-meaning but ultimately ineffectual Touch Bar
altogether.
</item 81>

<item 82>
Engadget’s October 2023 Prime Day coverage highlighted Sony WF-1000XM5 earbuds at $278—their then-lowest price, $22 off—with improved comfort, sound, adaptive
sound and Speak-to-Chat. Anker Soundcore Space A40 earbuds were $54, matching their low; features include adaptive ANC, multipoint pairing, wireless charging
and up to 10 hours’ battery. A 512GB MacBook Air with 8GB RAM was $1
</item 82>

<item 83>
WIRED recommends M3 MacBook Pros for buyers seeking Pro features below $2,000; the M2 Pro model is worth considering under $1,800, while the larger M3 Pro adds
screen size and performance. M3, M3 Pro, and M3 Max suit different workloads; the Pro is aimed at serious productivity and content creation. The M2 MacBook Air
offers everyday speed, battery life, MagSafe, and a 1080p webcam. The older M1 Air remains
</item 83>

<item 84>
WIRED’s 2023 Black Friday Apple deals include discounts on iPad accessories, a portable, lightweight tablet stand featured in its accessory and work-from-home
guides, and a compact Hyper dongle with 60-W USB-C, USB-A, MicroSD/SD, audio, and 4K/60-Hz HDMI. A portable monitor is praised as a space-saving second screen,
though it needs adhesive magnets and suits Slack more than color-critical work. Apple Watch Series 9 offers faster performance
</item 84>

<item 85>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Other SKUs with more RAM and storage are also on sale. $1,049 at Amazon

The 15.3-inch version of Apple’s MacBook Air is still down to $1,049 for an entry-level model with 8GB of RAM and a 256GB SSD. That matches the best price we’ve
seen and takes $250 off Apple’s list price. The MacBook Air is the top pick in our guide to the best laptops, and we gave the 15-inch model a review score of 96
earlier this year, as it covers just about all of the things we look for in a quality mainstream notebook. Compared to the 13.6-inch version, it also includes a
more powerful speaker system and a slightly upgraded GPU. The SSD in this base configuration is technically slower than the one in higher-capacity SKUs, but
that shouldn’t be a major problem unless you’re looking to do more complex work.
</item 85>

<item 86>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
This thing is going to get you through your next flight, no problem.

However, if you’re flying a lot and want a MacBook travel companion, I still recommend the 15-inch Air. It continues to be the best MacBook for the vast
majority of users. The 14-inch Pro is worth looking at gaming is important — though I’m still a long way off from recommending any Macs are pure gaming
machines. The 16-inch is the pick for those who really need to up their professional game, but still need some portability. For pure desktop power, the Mac
Studio and Mac Pro with the M2 Ultra is still king — until the M3 Ultra rolls out.

To state the obvious, the 16-inch MacBook Pro with M3 Max is the most powerful Apple laptop, ever. You’ll still get more performance out of the M2 Ultra in the
Mac Studio, but for most intents and purposes, this is the desktop of laptops. It’s big, heavy, expensive and powerful.
</item 86>

<item 87>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
M2 Pro MacBook Pro

As for the 14- and 16-inch MacBook Pros from early 2023 with M2 Pro / Max processors, they’re still more than capable — they may even be a better buy than the
new models if you can find them at a steep discount.

For example, the base 14-inch MacBook Pro with an M2 Pro chip, a 512GB SSD, and 16GB of RAM is selling for $1,629 ($370 off) at Amazon, which is a new low price
that may not last very long. However, the 14-inch model with 1TB of storage, a 12-core M2 Pro CPU, and 19 GPU cores is down to $1,999 (a steep $500 off) at B&H
Photo. Now we’re talking!

Sadly, the situation isn’t quite as good for the 16-inch MacBook Pro with the M2 Pro.
</item 87>

<item 88>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
That could all start with upgraded chipsets. It's been nearly 17 months since Apple's M2 system on a chip (SoC) debuted. With many manufacturers having an
annual cadence for their chipsets, it may be time for Apple to move onto the next generation. (No, shoving two M2 Max chips together isn't quite the same
thing.) For what it's worth, the M2 series debuted 19 months after the M1. So, if Apple announces the M3 at the Scary Fast event, the latest SoC would be
arriving after a similar period of time.

Apple analyst Ming-Chi Kuo has suggested that "M3 series MacBook Pro" will be the focus of the event, indicating that the company will have more than one new
SoC to reveal. As such, there's a chance that we could see an M3 Pro and maybe even an M3 Max during the Scary Fast showcase.
</item 88>

<item 89>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
You can see a pattern emerging. The M3 Max outperforms the M3 on everything (no surprise there) and the M2 Ultra on several single-core tests, while often
coming within spitting distance with some of the multi-core tests.

With GeekBench 6 Metal, which tests GPU performance during complex tasks, the M3 Max scored an average of 153273. That’s a nice increase over the M2 Max’s
131883 average, while still getting trounced by the M2 Ultra’s 208584. AMD’s cards still best even the top-performing Apple chips by a good margin, with the
Radeon RX 6900XT scoring 242924.

Relative to its own family of chips, the M3 Max is doing impressive things, given that the M2 Ultra tops out at a 24-core CPU, 76-core GPU and 32-core neural
engine. The Mac Studio’s large body and airflow system are also much more equipped to dissipate heat, when compared to the MacBook Pro’s compact profile.
</item 89>

<item 90>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The triangle computer shader makes processing complex geometrical images more efficient. That, in turn, allows for higher-quality graphics and more scene
detail.

The results are impressive. I’ve been spending a bit of time with the Soulslike title, Lies of P. It’s basically Pinocchio with more swords. It’s of a small –
but increasing – number of day-and-date releases for macOS. A couple of years ago, it would have been inconceivable for the operating system to get the game the
same day as PS5, Xbox Series X/S and Windows. That said, the macOS gaming library still has a long way to go.

Indeed, the gameplay was smooth and detailed – something that also would have seemed impossible not all that long ago. Sony’s PS5 DualShock controller connects
seamlessly and makes for a fun portable gaming experience.

One thing I noticed during last week’s presentation is that Apple is leaning less heavily on Intel comparisons.
</item 90>

<item 91>
Coverage highlights Apple’s 2023 MacBook lineup and holiday discounts. The 16-inch M3 Max MacBook Pro was praised as a powerful portable desktop, with a bright
XDR screen, extensive ports, four-display support, and 26-hour-45-minute battery test; reviewed setup cost $4,000. M3 Pro models suit demanding creative work,
while M3 is a more affordable Pro-feature option. M2 Airs were widely recommended for everyday use, especially the 15-inch model’s
</item 91>

<item 92>
WIRED’s 2023 Apple Black Friday roundup covers iPads, MacBooks, Apple Watches, Beats/AirPods, chargers, and accessories. The article says the current iPad
remains a solid choice despite rumors of a faster next-generation model next year. A compact USB-C hub adds passthrough charging, USB-A, HDMI, and headphone
ports. The first-generation Apple Pencil offers pressure and tilt sensitivity plus handwriting support. A newly released M3 MacBook Pro is already discounted,
with a
</item 92>

<item 93>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The best (and only) deal available right now on the creator-friendly laptop is at Amazon, where you can grab the base M2 Pro model for $2,299.99 ($200 off) with
512GB storage. That’s not great, but hopefully we see better deals before the laptop is no longer available new.

M1 Pro and M1 Max MacBook Pro

For now, the older 2021 MacBook Pros can occasionally be had for some steep discounts that actually make a two-generation-old laptop still worth considering.
You’re unlikely to find any base models still kicking around, but if you want a souped-up configuration on the cheap, you may be in luck.

The 16-inch MacBook Pro from 2021 with 16GB of RAM and an expanded 1TB of storage is available at B&H Photo for $1,799 ($900 off).
</item 93>

<item 94>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
I’ve begun thinking of the 16-inch MacBook Pro as something more along the lines of a portable desktop. That is to say that the M3 Max is plenty powerful for
even most professional uses. The chip also affords the laptop the ability to power up to four external displays, making it a fine workstation option for many.
When it’s time to take your work home (assuming you don’t live in France), you can pop it in your bag and take it with you. I would recommend against taking
your work (and large laptop) home with you every night, but you do you.

https://techcrunch.com/2023/11/06/apple-imac-m3-review/

The new MacBook Pro, which goes on sale this week, was announced at last week’s Scary Fast event, alongside a new iMac and — of course — several members of the
M3 line. That latter bit marked a big departure for the company, following rumors that Apple had planned the initial M3 launch for WWDC.
</item 94>

<item 95>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
It’s an improvement on the already excellent Elite controller, with deep customization, optional rear paddle buttons, a swappable D-pad, and analog sticks that
allow you to tailor its layout to suit your play style. $140 at Walmart$140 at Microsoft

Connectivity: Xbox wireless, Bluetooth, wired / Connector type: USB-C / Mappable rear buttons: Up to four / Software customization: Yes / Power: Built-in
rechargeable

The Xbox Elite Wireless Controller Series 2 is Microsoft’s fancied-up, premium version of the stock controller. It’s also older, having been released a year
before the Xbox Series X / S consoles arrived. So while it does sport a USB-C port and wireless support, it lacks the convenient Share button found on the
latest Xbox Wireless Controller. However, it makes up for that in droves with exceptional build quality, extra buttons, user-swappable sticks and D-pad, and
lots of customization.

If you pick up an Xbox Elite controller, you instantly recognize the quality of materials put into it.
</item 95>

<item 96>
The 2023 WIRED roundup highlights Apple-related Black Friday deals and accessories. A compact portable monitor is affordable and well-built, though its stand
wobbles when typing. Baggu’s 16-inch Puffy Laptop Sleeve offers protective padding, a secure Velcro closure, and room for accessories. Other picks include quiet
tactile keyboard switches, a minimalist microfiber desk mat that doubles as a mousepad, Incase’s ventilated, nonslip hardshell MacBook case, and the premium
Mac-layout Das
</item 96>

<item 97>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The supply chain ultimately thought different(ly). What announcing the M3, M3 Pro and M3 Max at once affords the company, however, is options — though less so
for the M3-only iMac.

Between the 14- and 16-inch MacBook Pros, you’ve got all three configurations covered. Presumably an M3 Ultra is also on the way in the not-too-distant future,
but will almost certainly be confined to desktops like the Mac Studio, and Mac Pro, owing to the limitations of system architectures. Apple also recently shot
down rumors surrounding a 27-inch iMac. The 14-inch MacBook Pro can be configured with any of the three new chips, while the 16-inch is limited to just the Pro
and Max.

Apple sent us the 16-inch with the M3 Max. The company, understandably, likes to put its best foot forward with this stuff (so yes, it’s also the Space Black
model).
</item 97>

<item 98>
The Verge’s December 2023 headphone deals include AirPods Max for $479.99 at Amazon (select colors) and Best Buy—$70 off the $549 MSRP. They lack lossless audio
but offer the list’s best transparency mode and premium aluminum, steel, and fabric construction. Beats Studio Pro, replacing Studio 3 after six years, improve
sound and noise cancellation, support lossless audio via USB-C, and include iOS and Android features such as Fast Pair and Google
</item 98>

<item 99>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
We recommend the M3 for anyone who wants some of the Pro features but doesn't want to drop almost $2,000 to get it.

This MacBook Pro (9/10, WIRED Recommends) is less than a year old, but we only recommend it if you can find it for under $1,800. It packs all the same features
as the latest version and the M2 Pro is more than capable of handling graphically demanding and intensive tasks. This is also the lowest price we've tracked for
this specific configuration.

This M3 Pro MacBook Pro is similar to the other model that's on sale. It just has a larger screen, a more powerful CPU, and slightly better graphics. Apple's
brand-new M3 chips are available in three different MacBook tiers—the M3, M3 Pro, and M3 Max (9/10, WIRED Recommends). They're all included in our guide to the
Best Laptops.
</item 99>

<item 100>
Black Friday deals include an M3 MacBook Pro with 16GB RAM for $150 off at B&H Photo, or an M3 Pro version for $2,199—$200 off. Engadget praised the new MacBook
Pros and named them top picks for creatives. The 15-inch M2 MacBook Air is $1,049 at Amazon and Best Buy, matching its recent all-time low; B&H offers $200 off.
</item 100>
=== END ITEM id=4b54249cda1d09c9 ===
