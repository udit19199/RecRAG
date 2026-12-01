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

=== ITEM id=d0d628588a39afb2 ===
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
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Other SKUs with more RAM and storage are also on sale. $1,049 at Amazon

The 15.3-inch version of Apple’s MacBook Air is still down to $1,049 for an entry-level model with 8GB of RAM and a 256GB SSD. That matches the best price we’ve
seen and takes $250 off Apple’s list price. The MacBook Air is the top pick in our guide to the best laptops, and we gave the 15-inch model a review score of 96
earlier this year, as it covers just about all of the things we look for in a quality mainstream notebook. Compared to the 13.6-inch version, it also includes a
more powerful speaker system and a slightly upgraded GPU. The SSD in this base configuration is technically slower than the one in higher-capacity SKUs, but
that shouldn’t be a major problem unless you’re looking to do more complex work.
</item 1>

<item 2>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Playing the Steam Decks back-to-back highlighted another significant quality-of-life improvement: heat management. My palms have gotten toasty playing the OLED
model, but they haven’t broken a sweat like they often do with the original. The new fan may be larger, but it’s not any louder, and it clearly works a treat.

The Steam Deck OLED has a new Wi-Fi 6E module and improved antennas that should enable faster downloads for anyone with a compatible router. I don’t have a 6E
router or multi-gigabit Wi-Fi, but with a regular Wi-Fi 6 router, the top download speed I saw on the new Steam Deck was 562mbps, which was about 10 percent
faster than the old Steam Deck, and 10 percent slower than the speeds I get on my MacBook Pro. The device uses Bluetooth 5.3 and adds a dedicated antenna, which
should improve functionality when using Wi-Fi and Bluetooth at the same time.
</item 2>

<item 3>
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
</item 3>

<item 4>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
Where the standard controller uses an unassuming plastic build, the Elite mixes higher-quality plastic with rubberized grips and bits of metal. Combine this
with its built-in rechargeable battery, and the Elite is noticeably heavier than its cheaper brethren. It also comes with a charging dock and zip-up case with
passthrough charging.

The Xbox Elite Series 2 is made from premium materials but has a nice, subdued aesthetic. The metal, dish-like D-pad is a small work of art. Sadly, however,
it’s a far cry from the best D-pad around. The four removable paddles on the rear sit beneath the trigger locks and charging dock pins.

As excellent as the fit and finish are, the key components that may give you a competitive edge are the hair-trigger locks and rear paddle buttons. In theory,
the hair trigger gets shots off faster when playing shooters, and the rear paddles allow you to jump, crouch, reload, etc., without taking your thumb off the
right stick for aiming.
</item 4>

<item 5>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
It rarely goes on sale.

This is our favorite external keyboard in our guide to Best MacBook Accessories. It's a great option if you're a fan of the Magic Keyboard and are looking to
fully replicate your MacBook setup. However, this version is fairly bare-bones—it doesn't come with a Touch ID button or the same function row keys as the
M-series MacBooks (that model isn't on sale, sadly). But it does come with the standard keys like playback controls, a Mission Control key, as well as a number
pad. This is also the lowest price we've tracked for this keyboard, so far.

The Studio Display (9/10, WIRED Recommends) has a spacious 27-inch display that's perfect for juggling multiple apps at the same time and a 5K resolution that's
stunningly sharp (there's no HDR though, so colors look slightly more contrasty and saturated compared to the neutral tones on Apple's Pro Display XDR).
</item 5>

<item 6>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Apple MacBook Pro M3

Apple released its its new M3-powered MacBook Pros just before Halloween, but the new notebooks are already on sale at Amazon, B&H and Best Buy. The entry-level
14-inch variant with the base M3 chip, 8GB of memory and 512GB of storage is $1,449, or $150 off Apple's list price. We note in our review that the M3 chip may
quickly begin to push the limits of what 8GB of RAM can handle, though. If you can afford to step up to a model with more memory, note that a version with
Apple's M3 Pro chip and 18GB of RAM is also $200 off at $1,799. An M3 Pro version of the larger 16-inch Pro, meanwhile, is $200 off at $2,299.

Hulu Black Friday deal

Hulu’s Black Friday deal is a great one for anyone who has not subscribed to the ad-supported tier yet.
</item 6>

<item 7>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
It also doesn’t apply to membership stores like Costco and Sam’s Club.

If you find a comparable product at a lower price during the return period, you can email HP at myhpsales@hp.com. This only applies to branded HP products and
doesn’t apply to products purchased during certain promotional events. This includes Green Monday and products on sale during the week of Thanksgiving and the
week after.

Lenovo matches pricing on comparable PCs from Lenovo, HP, or Dell with the same key specs as long as they’re sold through a list of recognized retailers. The
comparable PC must also be in stock and readily available from both Lenovo and the competing retailer, and you have to contact a Lenovo sales rep in order to
facilitate the match.

That said, you can’t take advantage of coupons or special discounts while receiving a price match, and the policy doesn’t apply to membership stores like
Costco. The policy also doesn’t apply to “Marketplace” items where third parties fulfill the order, so double-check that you bought the product directly from
the retailer.
</item 7>

<item 8>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It’s just $15.19 ($3 off) right now at Amazon. Razer’s wired Wolverine V2 Chroma has fallen to a new low at Amazon, where you can grab it for just $87.99 ($62
off). The terrific Xbox controller features a total of six remappable buttons — more than any other Xbox controller we’re aware of — along with clicky buttons
and an attractive touch of RGB lighting on the grips.

has fallen to a new low at Amazon, where you can grab it for just $87.99 ($62 off). The terrific Xbox controller features a total of six remappable buttons —
more than any other Xbox controller we’re aware of — along with clicky buttons and an attractive touch of RGB lighting on the grips. The cheaper Razer Wolverine
V2 controller in white with a built-in USB cable and no RGB lighting is also on sale at Amazon, currently at $45.99 ($54 off).

with a built-in USB cable and no RGB lighting is also on sale at Amazon, currently at $45.99 ($54 off).
</item 8>

<item 9>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Security researchers found that the feature, introduced in iOS 14, was not working as intended.

$400 million security acquisition: At a time when the tech industry in Israel is disrupted due to political events, Palo Alto Networks is acquiring Israeli tech
company Dig Security for an estimated $400 million. This acquisition will bolster Palo Alto’s cloud security-focused Prisma business.

I guess we gotta pay up: Paying off hackers in the event of a ransomware attack is pretty common practice, but it comes with a ton of pitfalls: You are trusting
anonymous criminals to do what they promised, and you may potentially be violating U.S. sanctions laws along the way.

What’s brewing on the silicon farm?

Apple’s “Scary Fast” October event saw the announcement of their new M3 chip lineup that includes M3, M3 Pro, and M3 Max. These chips, which were the highlight
of the event, will be integrated into the new 24-inch iMac and the new MacBook Pros.
</item 9>

<item 10>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It's only available with Tactile Quiet switches, but these are ideal if you typically work around other people and don’t want to disturb them.

This microfiber mat will keep your desk looking nice and clean. It also doubles as a giant mousepad. It only comes in black, but it's a great option if you're
looking for a desk mat that's minimalist and affordable.

Incase Hardshell Case Dots Photograph: Incase

This is currently our favorite MacBook case. We tested it with the 16-inch MacBook Pro (2021), but it’s available for a few MacBook models. It has rubberized
feet that prevent it from sliding, precise cutouts for all ports, and ventilation to keep the MacBook from overheating.

The Das Keyboard MacTigr (9/10, WIRED Recommends) is expensive, but it’s great for those in the Apple ecosystem with a dedicated Mac layout.
</item 10>

<item 11>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
I’ve begun thinking of the 16-inch MacBook Pro as something more along the lines of a portable desktop. That is to say that the M3 Max is plenty powerful for
even most professional uses. The chip also affords the laptop the ability to power up to four external displays, making it a fine workstation option for many.
When it’s time to take your work home (assuming you don’t live in France), you can pop it in your bag and take it with you. I would recommend against taking
your work (and large laptop) home with you every night, but you do you.

https://techcrunch.com/2023/11/06/apple-imac-m3-review/

The new MacBook Pro, which goes on sale this week, was announced at last week’s Scary Fast event, alongside a new iMac and — of course — several members of the
M3 line. That latter bit marked a big departure for the company, following rumors that Apple had planned the initial M3 launch for WWDC.
</item 11>

<item 12>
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
</item 12>

<item 13>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
The range still tops out at $649, but you’re getting a lot more for your money: All of the hardware improvements, 1TB of storage instead of 512GB and an
improved carry case that can pop out into a slimmer shell that’s smaller and easier to fit in a bag. As mentioned, it also has the same anti-glare etched glass
as the outgoing 512GB LCD model.

Finally, there’s also a Limited Edition version of the 1TB model, with a translucent shell and a customized carry case, which will be sold at $679. We imagine
stocks will not last very long, as it looks pretty rad:

Valve

While there are no concrete updates on future hardware developments, Valve engineer Pierre-Loup Griffais noted that, so long as interest in handheld gaming
remains high, the company has "plans for successive generations of handhelds." For now, Griffais explained, it's important to Valve that developers don't need
to "split their attention" between different performance targets.
</item 13>

<item 14>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Now it’s back down to that low at Amazon, Target and Best Buy. The smaller iPad got a refresh last year, adding a new Liquid Retina screen, a Touch-ID top
button instead of a Home button, and a USB-C charging. The performance is snappy and the integration with the second-generation Apple Pencil makes it excel as a
digital notebook. As we said in our review, with the mini, Apple “quashes notion that ‘smaller’ means ‘lesser.’”

Apple accessories Black Friday deals

$100 Apple Gift Card + $15 Amazon credit

If you purchase an Apple gift card totaling $100 or more from the retailer, you can get $15 in Amazon store credit for no extra cost. Just use the code
APPLET5USA at checkout to see the offer.
</item 14>

<item 15>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
That said, if you plan on going with a higher-spec configuration than that, you’ll likely want to spring for the M3 Pro model instead (see below).

The 14- and 16-inch MacBook Pros for late 2023 are another round of spec-bump models, much like their previous 2022 incarnations. Now starting with the M3 Pro
chip (or the speedier M3 Max) and 18GB of base RAM instead of 16GB, the new models remain targeted at creatives doing content work like video editing, photo
processing, and other graphical work. Like their predecessors and the M1 Pro generation before that, they offer MagSafe charging, three USB-C / Thunderbolt 4
ports, HDMI-out, and a full-size SD card slot, with prices starting at $1,999 for the 14-inch and $2,499 for the 16-inch.
</item 15>

<item 16>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Both Amazon and Best Buy are selling it for $739. The Ultra 2 has the same new chip as the Apple Watch Series 9 so it can perform the new Double Tap trick, but
also sports a more robust build and outdoor-specific features that make it suited to adventurers. There’s a siren to alert people to your presence as well as a
dive meter, waypoint setting capabilities and night mode to preserve your low-light vision. It's our recommended Apple Watch for adventurers.

Check out our guide to the best Apple Watches for 2023

Apple Watch SE

The most affordable smartwatch in the lineup is the Apple Watch SE, which is now down to $179. It has a list price of $249 but has regularly sold for $220
lately so this is still a significant deal. We called it the best smartwatch money can buy in our review when it came out in 2022.
</item 16>

<item 17>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
If you don’t want to change out batteries, we recommend this $44.99 8BitDo dual controller charging dock, which includes two rechargeable battery packs, enough
for two controllers.

Microsoft’s Xbox Elite Series 2 builds on the excellent foundation of Microsoft’s Xbox controller with features that enthusiast gamers may appreciate. It
features swappable stick caps and directional pads, adjustable tension for its analog sticks, and customizable back paddles. It also ships in a nice zip-up
case. If you want more buttons and tweakable settings in a controller, this might be worth its $178.99 price. This model is compatible with Xbox and PC.

If you don’t need all of the extra accessories that come with the Elite Series 2, Microsoft makes a cheaper Elite Series 2 Core. If you decide later on that you
want the paddles, zip-up case, and swappable sticks, you can buy this third-party kit on Amazon for $22.99.
</item 17>

<item 18>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Ultimately, whether it's worth getting a Nest Hub or Echo Show depends on what services you use: If you own a bunch of Nest devices and depend on apps like
Gmail, Google Calendar and Google Photos, Google's display will make sense. If you want a larger model with a webcam and stronger speakers, the 10-inch Nest Hub
Max is also on sale for $129.

Samsung T9 SSD

The latest Samsung T9 portable SSD is on sale for $110 right now for a 1TB drive, which is the best price it’s been since it came out last month. You can snag
this Black Friday deal from Amazon or Samsung directly. The T9 is the newest iteration of Samsung’s popular portable drive that we’ve long been fans of, and it
supports read and write speeds of up to 2,000 MB/s. It also has dynamic thermal guard to prevent overheating, plus it comes with a USB-C to C and USB-C to A
cords so you can use it with a variety of devices.
</item 18>

<item 19>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Currently, more than 10,000 titles on Steam fall under the playable or verified labels, with more added every day.

When will the Steam Deck OLED be available?

The Steam Deck OLED will go on sale on November 16th at 1pm ET, and Valve has units ready to ship that same day. The company has lowered the price of its LCD
lineup and will sell through its backstock of 64GB and 512GB models until they’re all gone. It’ll continue selling the 256GB LCD model at a reduced price of
$400, while the 512GB OLED model will cost $550 and the 1TB OLED model will cost $650. There’s also a limited edition 1TB OLED version priced at $680 that comes
with a special carrying case, a translucent gray body and orange accents.

Valve

Wrap-up

According to the developers I spoke with at Valve, this is the definitive version of the Steam Deck.
</item 19>

<item 20>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It's dipped lower to $899 in the past, and it hits this price often, but we still think this is a solid deal. However, if you want the latest version, it's
worth noting Apple is rumored to be launching an M3-powered version of the 13-inch and 15-inch MacBook Air next year. Keep in mind that this model drops to this
sale price relatively often.

If you want a bigger screen, the 15-inch MacBook Air (8/10, WIRED Recommends) is the first large-screen option within the Air lineup. It packs all the same
features as the 13-inch version including a redesigned chassis and 1080p webcam. The M2 also delivers excellent performance and solid battery life (with about
10 hours of use). For the smoothest experience, we recommend opting for 16 gigabytes of RAM if it's in your budget. It's also on sale for $1,449 ($250 off).
</item 20>

<item 21>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
I will say, however, that I have so far only triggered the fan during benchmarking. The Cinebench test was run with the system in high-power mode, a setting
that prioritizes performance over battery life. Low-power mode, naturally, does the inverse, while automatic (the default setting) does its best to split the
difference.

And Finally

Honestly, though, the battery might be the most exceptional bit here. The first thing I did upon receiving the system (after setup and charging) was a video
rundown — far and away the most lengthy part of testing. I looped a single movie (Bill & Ted Face the Music, for the record) in Apple TV, with brightness and
volume at their default settings. I kicked it off at 4:45PM on Tuesday, and it ran until 7:30 the following evening. That’s a runtime of 26 hours, 45 minutes.
This thing is going to get you through your next flight, no problem.
</item 21>

<item 22>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
But the standard-issue Xbox pad isn’t just great because of its connectivity. The hardware itself is excellent for the controller’s $60 asking price. The
sticks, buttons, triggers, and the sunken dish-shaped D-pad all feel impeccably tight, with the latter having a satisfying clickiness to it. If you’re a
hardcore fighting game fan, you may be better served by an arcade stick or a controller geared toward that genre — one with an impeccable D-pad like Hori’s
Horipad Pro — but the Xbox Wireless Controller is an exceptional jack-of-all-trades.

The only things it really lacks compared to pricier options are extra, customizable buttons and software tuning for things like stick sensitivity, though
Microsoft does offer cosmetic customization through its Xbox Design Lab, which ranges from $69.99 to $99.94 depending on the configuration. There’s a lot to
love about these controllers, whether you make your own or pick out one from the various colors Microsoft continues to offer.
</item 22>

<item 23>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
The price-match policy does not apply to special events like Black Friday, though, and you must bring the ad or listing with you in-store to the register.
Additionally, The Home Depot will only honor requests submitted by the original buyer — no friends or family allowed.

You could potentially buy HP’s Spectre x360 14 at a lower price thanks to HP’s price-matching policy. Image: Monica Chin / The Verge

According to HP’s website, the company will match the current pre-tax price for new comparable PCs and identical HP printer, display, and accessory model
numbers from nationally recognized online retailers, such as Dell, Amazon, Newegg, and Best Buy. The specs have to be the same, but the product model number
does not need to be identical for computers. You have to ask for the match at the time of purchase by calling 1-800-888-0229. You can’t request a price match
via email or chat, though, and the policy does not extend to items bought during promotional periods.
</item 23>

<item 24>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
That’s a nice bump over the M3 iMac’s 3024/11810. In our Mac Studio review, the M2 Ultra got 2819 single and 21507 multi-core. Taking a step back in time to
Geekbench 5 (which we’ve been running on M-series systems from the outset), the M3 Max gets a single-core score of 2323 and 23190 on the multi-core. That’s a
big performance increase over the M3 iMac’s 2191/10619 and the M2 Max 14-inch Pro‘s 1952/15249.

The M3 Max powering our Pro sports 16 CPU cores — that’s 12 performance and 4 efficiency — while the GPU packs in a whopping 40 cores. On Cinebench 2024, it
scored 142 for single-core and 1693 with the multi-core, compared to the M3 Max’s 138/617. You can see a pattern emerging.
</item 24>

<item 25>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
However, you can also get a tricked-out M1 Max (10-core CPU / 32-core GPU) model with 64GB of RAM and 2TB of storage for $2,499 ($1,800 off) at B&H Photo. I
know that’s not exactly affordable, but that laptop once sold for $4,299 and still performs well in 2023.

The best Mac Mini deals

The latest Mac Mini comes in a base configuration with Apple’s M2 processor or in a more powerful configuration with the M2 Pro. It’s an excellent upgrade to
one of the most affordable yet performant desktop computers you can get (as long as gaming isn’t your priority). The M2 Mac Mini starts with 8GB of RAM and a
256GB SSD for $599, while the M2 Pro model features a superior processor plus gigabit ethernet, 16GB of RAM, and 512GB of storage for $1,299.

The latter model also features an expanded port selection, from two USB-C ports to four.
</item 25>

<item 26>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
It's lighter and 20 percent faster than the original Apple Watch SE from 2020, and it features most of the same health tools as the new flagship Apple Watch
Series 9 — that includes heart rate notifications, Emergency SOS, Cycle Tracking, and Fall and Crash Detection. It also offers a comparable 18-hour battery life
and water resistance.

More smartwatch deals

Gaming deals

Why we like it

With $439 as the new all-time low price for this Xbox bundle, you're basically getting a free copy of Diablo IV on top of a $60 discount on the Series X (which
typically sells for $499.99 on its own). The only other retailer that was matching it at the time of writing was the Microsoft Store itself, and its markdown
seems to have popped up recently in response to Walmart's doorbuster: A post on the Xbox Wire had previously pegged its Black Friday price there at $509.99.
</item 26>

<item 27>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
But if you want to buy new and you’re looking to save whatever you can, here are the best MacBook Air, MacBook Pro, and Mac Mini deals available right now.

A note about discounted Intel-based Macs At this point, we don’t recommend buying any older Intel-based Macs. Retailers may try to tempt you with very low
prices on leftover new or refurbished stock, but there’s a reason nobody wants them anymore. They’re completely outclassed by all the newer models, unless you
have some super-niche Windows Boot Camp needs — and even then, consider what Windows apps you really need and if they work with Parallels.

The best MacBook Air deals

M1 MacBook Air

The MacBook Air is Apple’s entry-level laptop. It’s best suited for typical productivity work, with a comfortable keyboard, an excellent trackpad, and all-day
battery life.
</item 27>

<item 28>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Valve will be selling three models:

$649 - 1 TB OLED (up from 512 GB)

$529 - 512 GB OLED (up from 256 GB)

$399 - 256 GB non-OLED Steam Deck (up from 64 GB)

Plus, for a limited time, the company will offer a special edition 1 TB Steam Deck OLED made with a translucent shell for $679 — only in the U.S. and Canada.
Though let’s be real: This thing will sell like hotcakes and Valve will reconsider the definition of “limited supply.” Have I considered ordering one of these
limited editions? Yes. But I am also practicing restraint. Like, how many Steam Decks should one human have?

I suppose that’s the question, really. If you already have a Steam Deck, is the OLED model technically an incremental improvement? Yes. But you might find that
the screen and the battery justify the double dip.
</item 28>

<item 29>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
There were still a few during the event, but four-year-old non-proprietary chips are no longer the main point of comparison. Enough time and upgrades have
elapsed since the M1 arrived. In fact, this Friday marks three years since it was announced. Apple again,

Rendering speeds are now up to 2.5x faster than on the M1 family of chips. The CPU performance cores and efficiency cores are 30 percent and 50 percent faster
than those in M1, respectively, and the Neural Engine is 60 percent faster than the Neural Engine in the M1 family of chips.

It’s worth pointing out here that Apple’s chip numbering system isn’t as straight forward as it seems at first blush. For instance, while the M3 represents an
advance over the M2, you can still expect to see, say, the M2 Ultra to outperform the M3. Pros, Maxes and Ultras are progressively larger versions of their
baseline chip, containing more CPU, GPU and neural engine cores.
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
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
Hey, folks, and welcome to Week in Review (WiR), TechCrunch’s newsletter covering the past week (or so) in tech industry happenings. This week marked OpenAI’s
first-ever dev conference, where the Microsoft-backed AI startup announced a host of new products. But that was far from the only item of note.

In this edition of WiR, we spotlight Brian’s review of the 16-inch M3 Max MacBook Air and M3 iMac 24-inch; Mozilla betting on a decentralized social networking
future; Ford shuttering a company that was building an app for plumbers, electricians and other trades; and Tim Cook’s thoughts on generative AI. Also on the
agenda is WeWork officially filing for bankruptcy, Bumble getting a new CEO, and the spectacular failure of EV startup Arrival.

It’s a lot to get through, as always — so we won’t delay.
</item 31>

<item 32>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It also has cherry MX Red switches (that don’t get too loud), a two-port USB-C hub, and a high-quality all-metal build.

Photograph: Keychron

This is WIRED reviews editor Julian Chokkattu's current daily keyboard. You can use it wired or wirelessly via Bluetooth and it comes in several colors and
switches to pick from (it’s also RGB-backlit). The red switches aren’t very loud but are still clicky, and there’s a great knob for volume control. It’s
hot-swappable too, so you can change the switches whenever you’d like.

If you prefer low-profile keys, the K3 Pro is a solid choice. The keys have a tactile click, RGB lighting, and you’ll get around four to five days of battery
life (with the ability to charge it via the USB-C charging port). You’ll also get support for Via too, if you want additional software customization.
</item 32>

<item 33>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
MacBook Air (13-inch, 2022, M2)

The M2-powered, 13-inch MacBook Air is on sale for $929 at B&H Photo. It’s our top recommendation for a MacBook and beat out all brands in our laptop guide. The
M2 chip is impressively fast and capable, the design is solid and the display is lovely. It’s more than capable for both work and play and should give you years
of dependable use. But, again, the M3-enabled Airs are likely on their way in 2024. So if you know you’re drawn to the newest thing, you might want to wait.

MacBook Air (13-inch, 2020, M1)

The MacBook Air with the M1 chip is a couple years old at this point, but still officially part of Apple’s laptop lineup.
</item 33>

<item 34>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
As with the iPad Air, Apple is rumored to be launching a next-gen version next year with a faster processor, but this is still a solid tablet if you don't need
the latest and greatest.

We've used this hub with iPads, but it's also great for MacBooks. Plug it in via the USB-C port on your laptop and you'll have access to another USB-C port for
passthrough charging, a USB-A port, an HDMI output, and a headphone jack. It's also fairly compact and thin, so it won't add too much bulk to your laptop. It
dipped to $40 back in August, but we still think this is a good deal.

Apple Pencil Photograph: Apple

The first-gen Apple Pencil has been around for a while now, but it still functions well. It packs features like pressure sensitivity (the lines get thicker as
you press down harder on the screen), tilt sensitivity (for shading), and handwriting support within search fields and apps (like Notes).
</item 34>

<item 35>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Apple does say that if it reduces its price on an Apple-branded product within 14 days from when you received your item, you can visit an Apple Store or contact
the Apple Contact Center at 1-800-676-2775 to request a refund or get credit for the price difference. However, that doesn’t apply to special sales like Black
Friday or Cyber Monday.

B&H says that it might be able to honor a current lower price or match the price of a competitor, but it does so on a case-by-case basis. You have to contact
its Customer Service team using the on-site chat, email, or by calling 800-606-6969 / 212-444-6615.

Costco does not price-match with competitors. However, according to the website, it will issue a credit for the difference between the price a member has paid
and a promotional price if you bought the item online at Costco and requested the credit up to 30 days before the change in price.
</item 35>

<item 36>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
It’s more than capable for both work and play and should give you years of dependable use. But, again, the M3-enabled Airs are likely on their way in 2024. So
if you know you’re drawn to the newest thing, you might want to wait.

MacBook Air (13-inch, 2020, M1)

The MacBook Air with the M1 chip is a couple years old at this point, but still officially part of Apple’s laptop lineup. It dropped to an all-time low of $750
for October’s Prime Day at Amazon and now Amazon and Best Buy are selling it for the same price. It’s the budget pick in our guide to MacBooks and the top pick
in our guide to budget laptops. Check out our review from when it first came out in which we praised its quick speeds, excellent screen and good battery life.
</item 36>

<item 37>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Because while Valve hasn’t upped the horsepower, it has improved practically everything else. The Steam Deck OLED has longer battery life, faster Wi-Fi, and a
stand-alone Bluetooth module. And the screen isn’t just OLED; it’s HDR OLED — the first HDR OLED screen on any gaming portable, with a peak brightness of 1,000
nits for HDR content and 600 nits for SDR (for comparison, the original screen’s peak brightness was 400 nits). And somehow, with all of these additions, the
Steam Deck OLED is lighter.

So, goodbye, old Steam Deck; hello, new Steam Deck.

The Steam Deck OLED delivers on Valve’s original promise

OLED is in the name for a reason.

The OLED panel in the new Steam Deck is lighter, thinner, and more power efficient than its LCD predecessor. It’s also bigger and faster. Though the device has
the same shape as the original Steam Deck, smaller screen bezels allow for a display that’s slightly larger, at 7.4 inches compared to 7 inches.
</item 37>

<item 38>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
If you've got your gift list handy, now's a good time to start checking it off so you won't be pressed for time or funds when Black Friday and Cyber Monday come
around next month. A few deals are just for Prime members, but many are open to anyone looking to save. If you want to take advantage of some great tech deals,
here are all of the best deals we found for October Prime Day.

Apple AirPods Pro

The second-generation AirPods Pro have dropped to $189 for Prime Day. Apple made a ton of small but noticeable improvements to these models, so now they have
better sound quality, noise cancelation and Transparency Mode. There remains no competition if you have an iPhone and live within the Apple ecosystem — these
are the best earbuds to get if you fall into that category.

Apple Watch SE

The Apple Watch SE is on sale for $199 right now.
</item 38>

<item 39>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
He found the iMac to be lacking and not necessarily worth the upgrade from the 2021 model, excepting the M3 chip, which brings “impressive” performance gains
over the already-powerful M1. As for the M3 Max MacBook Pro, Brian reports that, at $2,500 (plus some pricey add-ons), it successfully splits the difference
between the Mac Studio and MacBook Air.

Mozilla bets on a decentralized future: Sarah spoke with Mozilla senior director of content Carolyn O’Hara, who outlined Mozilla’s strategy where it concerns
the “fediverse” — a collection of decentralized social networking applications, like Mastodon, that communicate with one another over the ActivityPub protocol.
The idea, O’Hara said, is to rethink social networking from the ground up.
</item 39>

<item 40>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
You’ll also get support for Via too, if you want additional software customization.

This is WIRED reviews editor Julian Chokkattu's favorite portable monitor. It's a great second screen that doesn't take up any desk space, but it does require
sticking adhesive magnets onto your laptop. It's best suited for 13- to 14-inch laptops and is best for apps like Slack rather than anything that needs crisp
colors. It drops to this price often, but is still a good deal.

Apple Watch Deals

Read our Best Apple Watch guide for an overview of the company's smartwatches.

Apple Watch Series 9 Photograph: Apple

The Series 9 (7/10, WIRED Recommends) is the latest Apple Watch. If you're looking to upgrade, it offers faster performance, improved battery life, and a
brighter display. There's also a new Double Tap feature that will trigger functions like playing music or hanging up a call by tapping your index finger and
thumb.
</item 40>

<item 41>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
They carry a list price of $169 but often sell for closer to $150, so this is $10 off the usual. These non-Pro AirPods came out in 2021 and got a review score
of 88 from us. They pair quickly with iPhones and are a good complement to Siri’s helpfulness. They don’t have ANC however — you’ll need to go for the AirPods
Pro for that feature — but they do have Adaptive EQ which monitors and adapts sound in real time. The fit is comfortable and they’re water-resistant so they can
handle workouts or the weather.

Apple Watch Cyber Monday deals

Apple Watch Ultra 2

The Apple Watch Ultra 2 is now $739, which is $60 off. It sold for $9 less during Black Friday and is one of the few Apple products to not maintain its pricing
for Cyber Monday. Both Amazon and Best Buy are selling it for $739.
</item 41>

<item 42>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
We found it comfortable for typing and like that it acts as a cover when closed.

Check out our guide to the best iPad accessories for 2023

Apple AirTags

A four-pack of Apple AirTags is $80 right now at Amazon, thanks to a 19 percent discount. They go for $29 each at full price, so the deal will save you $9 a
pop. AirTags are our top picks for Bluetooth trackers for iPhone users as they tap into Apple’s disturbingly vast FindMy network, using other Apple mobiles to
find your lost stuff. If you want just a single AirTag, you can grab one for $24 (a $5 discount) at Walmart and Target.

Apple Pencil

Apple now makes three different Apple Pencils. The original recharges via Lightning. The second generation recharges wirelessly and the new USB-C looks a lot
like the first generation, but charges via USB-C instead of lighting. Each one has different iPad compatibility with iPads.
</item 42>

<item 43>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
Those get you the option of transition lenses, too, though the third-gen Echo Frames are at least on a similar playing field when it comes to style. Likewise,
the Bose Frames Tempo and Soprano have a retail price of $249 — and can be found on sale for around $200. Those have similar battery life and better sound
quality.

Audio definitely leaks on these in quieter spaces.

These make some small moves in the right direction. Again, improving the range of available styles was a much-needed change. It’s good to beef up the audio, but
it wasn’t enough of a change to make these stand above the competition or a compelling alternative to wireless earbuds. But perhaps most crucially, I wasn’t
convinced to use Alexa more than I otherwise would have. As it stands, I think Amazon’s getting there with form. It’s just not quite there with function.
</item 43>

<item 44>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
The chip behind double tap

Double tap technically isn’t a new gesture so much. In 2021, Apple introduced Assistive Touch, an accessibility feature designed for people with limb
differences or mobility issues. The idea was to give these folks a way to navigate through menus and control the Apple Watch without needing a second hand.

On the surface, it can seem like double tap is a rebadged version of Assistive Touch. That’s led to understandable confusion as to how the two features differ —
and why double tap isn’t available on older Apple Watches that support Assistive Touch (Series 4 or later, including the first-gen SE and Ultra).

The short answer is that the Apple Watch Series 9 and Ultra 2 have a more powerful chip. Specifically, the new S9 features four neural engines for machine
learning, which is what powers double tap. On older watches, Assistive Touch was run on the main CPU. But is that distinction really enough to make a
difference?
</item 44>

<item 45>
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
</item 45>

<item 46>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
(Parts will once again be sold through iFixit.) However, I did enjoy the new power supply, with its faster charging (45 minutes gets you from 20% to 80%) and
2.5-meter cable that stretches the length of my couch.

One small, charming detail: The carrying case now has a tinier carrying case within it. If you want to be extra cautious, stick to the original bulky case. But
if you need to toss the Steam Deck in your backpack for a day trip? Go with the slim case that has funny little thumbstick nipples!

All of the tweaks, large and small, amount to a perfect handheld — made better by the price, which remains the same as the original Steam Deck available today,
just that the OLED will come with more stuff.
</item 46>

<item 47>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
The Beats Studio Pro normally go for $349.99, but right now they are on sale for $271.15 in blue at Amazon, while you can get them in other colors for $299.99
from Best Buy and Verizon.

Beats Fit Pro deals

The Beats Fit Pro are the latest fitness earbuds from Apple and offer a sportier design and better sound than the first-gen AirPods Pro. The wing tips help to
keep them in place when you’re active, while also ensuring they remain comfortable over long listening sessions. Their functionality with Android phones is
slightly limited, but if you use an iPhone, you get all the conveniences of Apple’s H1 chip and deeper OS integration and connectivity. Their only real downside
is that the included charging case is overly large and lacks wireless charging (which is more forgivable at lower price points).
</item 47>

<item 48>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
If you want just a single AirTag, you can grab one for $24 (a $5 discount) at Walmart and Target.

Apple Pencil

Apple now makes three different Apple Pencils. The original recharges via Lightning. The second generation recharges wirelessly and the new USB-C looks a lot
like the first generation, but charges via USB-C instead of lighting. Each one has different iPad compatibility with iPads. While that part is confusing, the
pencil itself is rather elegant and one of the best accessories for your iPad. The 2nd generation stylus is down to $80 right now, while the USB-C model is down
to $71 at Amazon.

Apple TV 4K

The Apple TV 4K is our favorite premium streaming device and is currently $125 at B&H Photo. That's not a huge discount, but the streaming box rarely goes on
sale.
</item 48>

<item 49>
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
</item 49>

<item 50>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$50 at Best Buy

Google Nest Hub (second-gen) $ 60 $ 100 40 % off $ 60 $ 60 $ 100 40 % off The second-gen Nest Hub is Google’s smallest smart display, with a seven-inch
touchscreen that can automatically adjust itself to the lighting in your room. What’s new in the latest version is its ability to automatically track your sleep
patterns with its Soli radar chip. Read our review. $60 at Walmart

The best gaming deals

Sony InZone H9 $ 245 $ 300 18 % off $ 245 $ 245 $ 300 18 % off The H9 is at the top end of Sony’s InZone gaming headsets. It features active noise cancellation,
compatibility with both PCs and the PlayStation 5, and can simultaneously connect to two devices (one over 2.4GHz wireless and one over Bluetooth).
</item 50>

<item 51>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The best MacBook Pro deals

The MacBook Pro line is once again in a transitional phase. Apple announced Macs using a new M3 processor at its “Scary Fast” event the night before Halloween,
including a new 14-inch MacBook Pro that replaces the 13-inch M2 model. That means Touch Bar Macs are finally dead, but some of those outgoing M2 models are
still available for now. You’ll find any deals on them further down, but first, let’s focus on the new M3 generation.

M3 and M3 Pro MacBook Pro

The new entry point into the MacBook Pro world is a MagSafe-equipped MacBook Pro that uses the existing 14-inch design and slightly pares it down. The 14-inch
M3 MacBook Pro has the same 3024 x 1964 resolution display and 120Hz refresh rate as its pricier siblings, and in addition to a MagSafe charging port, it has an
SD card slot and HDMI port.
</item 51>

<item 52>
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
</item 52>

<item 53>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Walmart doesn’t price-match the prices of its competitors, though Walmart’s online store offers price-matching on items purchased from Walmart stores if the
item is in stock at Walmart.com.

However, the policy doesn’t apply to those who live in Alaska, Hawaii, or Puerto Rico. Additionally, it doesn’t apply to special event prices, like those seen
during Black Friday. Walmart also does not retroactively price-match items bought from Walmart.com that have dropped in price after the time of purchase. The
retailer additionally doesn’t price-match items purchased from Walmart Marketplace retailers or third-party sellers.

Apple doesn’t offer a price-matching policy, though you can price-match on devices like the 15-inch MacBook Air — assuming it’s on sale — elsewhere. Photo by
Amelia Holowaty Krales / The Verge

While we’ve seen some claims that Apple will price-match up to 10 percent for products bought at certain major retailers, there is no official policy on the
company’s website.
</item 53>

<item 54>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It comes equipped with a 10.9-inch LCD screen, slim bezels, a USB-C port Touch ID built into the top power button, and the same M1 processor as the 2020 MacBook
Air. It packs support for the Smart Keyboard Cover, Magic Keyboard Cover, along with the second-generation and USB-C Apple Pencil. It's worth mentioning Apple
might be launching a new version next year, but the M1-powered iPad Air is still a great choice.

The iPad Mini (8/10, WIRED Recommends) is our favorite tablet for travel. It's small enough to slip into my tote bag and fits perfectly on an airplane tray
table. The 8.3-inch display is great for reading ebooks, watching movies, sketching, and taking notes (it's compatible with the second-generation and USB-C
Apple Pencils). Powered by the A15 Bionic processor (the same one found in the iPhone 13), it can easily handle taxing apps and games.
</item 54>

<item 55>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
There's even a built-in display to monitor stats like temperature and remaining battery percentage.

This heavy metal brick is a good option for charging laptops and smaller gadgets. It packs 20,000 mAh and supports a wide variety of fast charging standards.
There is one USB-C PD port rated at 65 watts, two USB-A QC ports at 30 watts apiece, and a micro-USB input (though you are best using the USB-C to recharge it).
We haven't seen it go on sale very often.

This travel kit from ESR works well if you want something that can prop your iPhone in portrait or landscape orientation. It can also display your Apple Watch
in Nightstand mode, so you can peek and see how long before you must get out of bed. The main body folds open with a MagSafe charging pad for your iPhone and a
slot behind for your AirPods. We have seen this dip a little lower, but this is still a solid deal.
</item 55>

<item 56>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Apple Watch Black Friday deals

Apple Watch Ultra 2

Photo by Cherlynn Low / Engadget Apple Watch Ultra 2 $730 $799 Save $69 with coupon The Apple Watch Ultra 2 has hit a new low price of $730, which is $69 off
and cheaper than it was for October's Prime Day. Clip the on-page coupon to get the full deal. Save $69 with coupon $730 at Amazon

The Apple Watch Ultra 2 is now $730 with an attached coupon, which is $69 off and a new low price. Get the deal at Amazon or without the coupon at Best Buy for
$739. The Ultra 2 has the same new chip as the Apple Watch Series 9 so it can perform the new Double Tap trick, but also sports a more robust build and
outdoor-specific features that make it suited to adventurers. There’s a siren to alert people to your presence as well as a dive meter, waypoint setting
capabilities and night mode to preserve your low-light vision.
</item 56>

<item 57>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
Surprise! Valve has announced a new Steam Deck and — double surprise — we’ve already reviewed it. It might not look like a big change from the outside, but the
Steam Deck OLED is a thorough mid-cycle refresh of a machine that’s not even two years old. At the same time, Valve is also adjusting the configuration of its
entry-level model, making it a far more compelling option. Apologies to anyone who literally bought a Steam Deck yesterday.

At an event held for press prior to the device's launch, Greg Coomer, a product designer at Valve, called the new model "the definitive version of the Steam
Deck." He explained that the device contains many things the company wanted to include at the LCD model's launch but wasn't able to, along with some additions
based on community feedback.

As its name suggests, the most noticeable upgrade to the Steam Deck OLED is the display. The original Steam Deck had a 7-inch 800p LCD running at 60Hz.
</item 57>

<item 58>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
Photograph: Amazon

Apple's AirTags are a handy way to keep track of your stuff (as long as you're careful to make sure you're not being tracked without your permission). These
often go on sale, but if you're itching to pick up a pack of them, now's as good a time as any.

Apple's official MagSafe case has accurate cutouts for ports, clicky buttons, and it protects the entire bottom edge of the phone. It comes in a variety of
colors too. Select colors are also on sale for the iPhone 15 Pro Max for the same price.

This collab between the two brands brings the rugged design from Nomad's cases and the SlimLink MagSafe mount system from Peak Design. It's a great combo that
gives you more security when mounting your iPhone 14 Pro or iPhone 14 Pro Max.

Tired of people glancing at your display in public? The Glass Elite Privacy 360 will block anyone from seeing content on your screen from the sides.
</item 58>

<item 59>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It’s also super compact and portable. Our only complaint is that, while you can adjust the stand's angle up to 45 degrees, it’s too wobbly to type on if you're
using the laptop's keyboard.

This is both an affordable and well-built monitor. WIRED reviews editor Julian Chokkattu has used it for years now and it's served him well. While the price
often dips under $100, this is a few dollars lower than we've tracked.

Baggu Puffy Laptop Sleeve Photograph: Baggu

You'll see the discount at checkout. The 16-inch version Baggu Laptop Sleeve in Sherbert Cherry looks just as cute in person as it does online. The puffiness
provides plenty of protection, and the Velcro closure is strong enough you don’t have to worry the laptop will slide out. We tested it with the 15-inch MacBook
Air, which left space to squeeze a keyboard and mouse into the sleeve as well.
</item 59>

<item 60>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
It’s certainly a system that’s likely to last you a while. It’s true that Apple is currently on a one-year upgrade cycle for it first-party M-series chips, but
it’s genuinely tough to imagine and advanced as pronounced as the one it made from Intel to in-house silicon happening any time soon. There’s no such thing as a
future-proofed laptop, so the best you can hope for is one that will give you good mileage. That certainly applies here.

Along with building new chips, Apple has spent the last few years listening to consumers in a way it hadn’t for decades. That means finally updating the camera,
building a better keyboard (the class action settlement probably tipped the scales as well) and ditching the well-meaning but ultimately ineffectual Touch Bar
altogether.
</item 60>

<item 61>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
A recent update added an “Adaptive Audio” mode that dynamically blends its ANC and transparency modes based on your surroundings, while the new USB-C model
comes with improved dust resistance alongside the new charging port. That said, you really need to be committed to the Apple ecosystem to get the most out of
this, and the six-hour battery life is just OK. We gave the AirPods Pro a score of 88 last year.

Apple AirPods (2nd Gen)

Apple AirPods (2nd Gen) $89 $129 Save $40 See at Amazon

Apple’s second-gen AirPods, meanwhile, are back down to $89. That’s $10 off their usual street price. We can’t broadly recommend the base AirPods to most people
these days, as their one-size-fits-all design won’t work for everyone and there are better-sounding options for the money.
</item 61>

<item 62>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
AirPod Black Friday deals

AirPods Pro (2nd gen, USB-C)

When Apple announced the new iPhone 15 and its conversion to USB-C charging, the company also revealed the second generation AirPods Pro with the same
connector. That version has dropped to $190 at Amazon, Target, Best Buy. They’ve gone or as low as $189 recently, so this is within a dollar of that price.
Other than the port, the hardware hasn’t changed so you’re still getting the earbuds we named the best pick for iPhone users in our guide. In addition to
pairing well with Apple’s handsets, the buds also offer one of the best transparency modes on the market along with solid ANC and richer fuller sound than the
previous generation Pros. The Lightning version is on sale for $169 at Walmart and $185 at Verizon.
</item 62>

<item 63>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
However, this version is fairly bare-bones—it doesn't come with a Touch ID button or the same function row keys as the M-series MacBooks (that model isn't on
sale, sadly). But it does come with the standard keys like playback controls, a Mission Control key, as well as a number pad. This is also the lowest price
we've tracked for this keyboard, so far.

Apple Studio Display Photograph: Apple

The Studio Display (9/10, WIRED Recommends) has a spacious 27-inch display that's perfect for juggling multiple apps at the same time and a 5K resolution that's
stunningly sharp (there's no HDR though, so colors look slightly more contrasty and saturated compared to the neutral tones on Apple's Pro Display XDR).
Although it's pricey, this is an excellent monitor for those who want a really accurate and sharp screen. Equipped with a 12-megapixel camera, along with
built-in mics and speakers, it's ideal for video calls too.
</item 63>

<item 64>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
M2 MacBook Air

As for the newer, fancier 13-inch MacBook Air with M2, the base model with 256GB of storage and an eight-core GPU recently got a price drop. Along with
introducing a 15-inch M2 Air, Apple announced during this year’s WWDC that the 13-inch model now starts at $1,099 instead of $1,199. As for deals, the 13-incher
is currently selling for $899 ($200 off) at B&H Photo, Additionally, Best Buy and B&H Photo are offering an equal diacount on the upgraded configuration, which
can be had with a 512GB SSD and 10-core GPU for $1,199 ($200 off).

The M2 MacBook Air is a super slim and light laptop with a 1080p webcam that’s actually usable as well as a handy magnetic charger that frees up one of its
precious two USB-C ports.
</item 64>

<item 65>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Back in April 2021, the company finally started bumping its webcams from 720p to 1080p. It was a long-awaited refresh for a company that puts so much emphasis
on its mobile imaging. The new hardware was coupled with improvements brought on by the M1’s on-board digital signal processing. While the camera hardware has
remained the same since, updates to the chips have further tweaked picture quality. As it stands now, the webcam is totally fine, and the addition of portrait
and studio lighting modes further improve its. Portrait mode does still have some trouble with edges. I wear over-ear headphones while podcasting, and it hasn’t
quit figured out what to do with the gap between the band and my head.

Frankly, however, Apple’s biggest enemy here is itself. Continuity Camera is a game changer for many. The system lets a mounted iPhone take over webcam duties,
and there’s really no comparing the two. I never go on a trip without the Belkin MagSafe camera mount.
</item 65>

<item 66>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
The PDP Victrix BFG Wireless Controller for PlayStation 5, PS4, and PC in its Call of Duty: Modern Warfare II-branded black-and-gold design is on sale at Amazon
for $169.99 ($30 off). I know this controller looks very Extra (and it is), but it’s a very versatile DualSense alternative if you like FPS and fighting games.
It’s got multi-stage hair triggers, and its sticks and face buttons can be swapped out for an Xbox-style layout or as a six-button fightpad.

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

Wireless gaming headsets, Laptops, and PC accessories

Asus ROG Flow Z13 $ 893 $ 1300 31 % off $ 893 $ 893 $ 1300 31 % off The ROG Flow Z13 is a gaming tablet with a detachable keyboard, kickstand, and plenty of
chops for QHD gaming.
</item 66>

<item 67>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

There are still tons of Apple Black Friday deals you can shop for online; these are our favorites.

Most of Apple’s current-generation devices went on sale for Black Friday — and most of those deals look like they’ll carry over through the weekend and into
Cyber Monday. That means if you were otherwise occupied on Friday, you can still save on iPads, Apple Watches, MacBooks, AirPods and more. Some of the prices
are new lows and many others match the record prices we’ve seen previously. We’ve tested and reviewed nearly every device below, so check out the links to our
full reviews and guides if you need help deciding which deals to snag. These are the best Apple Black Friday deals you can still get today from retailers like
Amazon, Target, Best Buy and B&H Photo.
</item 67>

<item 68>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
They're all included in our guide to the Best Laptops.

Apple's brand-new M3 chips are available in three different MacBook tiers—the M3, M3 Pro, and M3 Max (9/10, WIRED Recommends). They're all included in our guide
to the Best Laptops. The M3 Pro falls in the middle as far as processing power and speed goes, but it's still blazing fast. We recommend that you opt for the
Pro if you’re a serious productivity user or content creator. This deal matches the best price we've seen so far.

MacBook Air Photograph: Apple

The MacBook Air (7/10, WIRED Recommends) packs a modern design complete with a MagSafe connector so the laptop won't fly off if you accidentally trip on the
cable. Thanks to the M2 chip, it also delivers plenty of power for everyday tasks, solid battery life, and a 1080p webcam.
</item 68>

<item 69>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Apple fans love a new color. In the case of the MacBook line, it could be attributable to the fact that there’s little variation in the laptops’ aluminum
design. The last few generations have traded almost exclusively in space gray and silver (dark and light gray, essentially). The new Airs opened this up a bit,
however, with the addition of starlight (a subtle light-gold) and midnight (a much darker gray). The space black is a nice addition. It gives off a nice glow
when the light hits it. The biggest thing here, however, is the fingerprint factor. The Airs I’ve tested were silver and starlight, so I can’t really speak to
this directly, but the midnight Air is a notorious fingerprint magnet. There are pages and pages of conversations about it on Reddit, including “tips” for a
fingerprint-free midnight Mac. Have you tried typing in gloves? Not easy.
</item 69>

<item 70>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The first thing to know about the Steam Deck OLED is that it’s not the Steam Deck 2. The Steam Deck OLED is a mid-cycle refresh from Valve, similar to the
Switch OLED upgrade, but there’s a lot more going on internally here. Its screen is better, its battery life is better, its thumbsticks are better, the haptics
are better, and its chip and thermals are better. One thing that hasn’t changed is its form factor — this is still one of the biggest babies on the handheld
block.

The new Steam Deck’s main upgrade is its OLED screen, which replaces the original LCD and, crucially, has native support for HDR and faster frame rates. The
OLED also has smaller bezels, making the display larger at 7.4 inches, compared with the original 7-inch screen.
</item 70>

<item 71>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
In fact, it shouldn’t go unremarked upon that the arrival of the new 14-inch signaled the merciful end to that particular technology, as the last Touch Bar Mac
— the 13-inch Pro — was replaced by the new 14-inch model.

Design

I would say, more than anything, the thing I miss moving from the MacBook Pro to the Air is the ports. True story: At last year’s CES, I had to locate an Apple
Store in the Venetian because my external SD reader failed (I won’t say which TechCrunch staff member laughed at me in that predicament, but they know who they
are). I understand that an SD reader is kind of a niche need in these days of everyone shooting everything on their, so I can at least understand Apple’s
justification for keeping it to the Pro system (the new iMac doesn’t have one, either).

Ports are a different story. More ports is better. It’s simple math. People can’t get enough of the things.
</item 71>

<item 72>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
However, using that many buttons on the back of the controller definitely takes some adjustment. You have to train new muscle memory, and since it requires
dexterity with more fingers, they’re not for everyone.

These premium features come at a steep cost, too. The Elite Series 2 is normally priced at $179.99, and even though it occasionally drops to $139.99, it’s still
more than twice as expensive as a regular Xbox controller. You have to really want its extra features and user customization, and if you’re not using its rear
paddles or the software adjustments for stick sensitivity, you’re not getting your money’s worth. (And if you want to customize the colors, you’re looking at
$209.99 for the Design Lab “Elite Package.”)

Microsoft also has a stripped-down Elite Series 2 “Core” version for $129.99, which is the same controller in white-and-black, red-and-black, or blue-and-black
finishes without the rear paddles, accessory charging case, or extra stick toppers and D-pad.
</item 72>

<item 73>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The triangle computer shader makes processing complex geometrical images more efficient. That, in turn, allows for higher-quality graphics and more scene
detail.

The results are impressive. I’ve been spending a bit of time with the Soulslike title, Lies of P. It’s basically Pinocchio with more swords. It’s of a small –
but increasing – number of day-and-date releases for macOS. A couple of years ago, it would have been inconceivable for the operating system to get the game the
same day as PS5, Xbox Series X/S and Windows. That said, the macOS gaming library still has a long way to go.

Indeed, the gameplay was smooth and detailed – something that also would have seemed impossible not all that long ago. Sony’s PS5 DualShock controller connects
seamlessly and makes for a fun portable gaming experience.

One thing I noticed during last week’s presentation is that Apple is leaning less heavily on Intel comparisons.
</item 73>

<item 74>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
The new Fusion Pro 3 is significantly lighter than its predecessor, plus it has a more compact case and is $10 cheaper — offering quite the value for $79.99
(especially if it starts going on sale). The older Fusion Pro 2 is still fine, especially if you prefer detachable rear paddles to built-in buttons, but at this
point, it’s only worth it for that preference or if it’s heavily discounted.

PowerA Fusion Pro 3 $ 79 The Fusion Pro 3 is the latest version of PowerA’s affordable alternative to premium controllers like the Xbox Elite Series 2. It comes
with swappable sticks, friction rings, a compact zip-up case, and features four programmable buttons built into its rear. $79 at Amazon$80 at PowerA

The best premium Xbox controller

Xbox Elite Wireless Controller Series 2 $ 140 $ 180 22 % off $ 140 $ 140 $ 180 22 % off The Xbox Elite Series 2 is easily one of our favorite controllers at The
Verge.
</item 74>

<item 75>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It dipped lower to $40 back in July, but this is still a solid deal.

Satechi's four-port hub is a little too large, considering the number of ports you get, but there's a good reason for that. Pop off the aluminum cover and
you'll find a slot for an M.2 SATA solid-state storage drive slot. That means access to an external SSD, along with two USB-A jacks, one 100-watt USB-C
pass-through charging port, and a 4K HDMI at the same time. I did not have an M.2 SATA drive to test, but this 1-terabyte card should work. Just know that
Satechi's hub does not support NVME M.2 cards.

Photograph: Otterbox

This is our Runner-Up pick in our guide to the Best Apple 3-in-1 Wireless Chargers.
</item 75>

<item 76>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
They deliver even more value to Pixel phone owners as well, who can enjoy exclusive access features like head tracking spatial audio and Google’s Clear Calling,
which reduces background noise during calls.

Google’s Pixel Buds Pro $ 117 $ 200 42 % off $ 117 $ 117 $ 200 42 % off Google’s Pixel Buds Pro are the company’s first earbuds to include active noise
cancellation. They combine impressive sound, great battery life, and good comfort — all without the connection issues of earlier models. And right now, Verge
readers can pick them up at Wellbots for $116.99 ($83 off) with offer code VERGE83. $117 at Wellbots

Speaking of Google gadgets, right now Verge readers can save an extra $80 on the already discounted Google Pixel Watch when they use promo code VERGEPIX80 at
Wellbots, which drops the checkout price to $199.99.
</item 76>

<item 77>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$245 at Amazon$250 at Best Buy

Seagate Storage Expansion Card (1TB) $ 130 $ 220 41 % off $ 130 $ 130 $ 220 41 % off Proprietary SSD expansion for the Xbox Series X / S consoles. The
plug-and-play drives are designed to be as fast as the Xbox internal SSD and are sold in 512GB, 1TB, and 2TB configurations. $130 at Best Buy

The best TV and streaming device deals

2022 Samsung The Frame TV (55-inch) $ 1000 $ 1500 33 % off $ 1000 $ 1000 $ 1500 33 % off Samsung’s art-inspired 4K TV features a QLED display and an anti-glare
matte display, which provides artwork and photos with qualities that resemble an actual canvas.
</item 77>

<item 78>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Now it’s back down to that low at Amazon, Target and Best Buy. The smaller iPad got a refresh last year, adding a new Liquid Retina screen, a Touch-ID top
button instead of a Home button, and a USB-C charging. The performance is snappy and the integration with the second-generation Apple Pencil makes it excel as a
digital notebook. As we said in our review, with the mini, Apple “quashes notion that ‘smaller’ means ‘lesser.’”

Apple iPad (9th generation)

For a few hours during the Black Friday sales, the 9th generation iPad went as low as $229 at Amazon. That deal appears to have sold out, but if you still want
the prior generation standard Apple slate, it's now $80 off the MSRP from Walmart. That's about the same as it's sold for these past few months. But we still
think it's a good buy and recommend it as the best budget iPad you can buy.
</item 78>

<item 79>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
This thing is going to get you through your next flight, no problem.

However, if you’re flying a lot and want a MacBook travel companion, I still recommend the 15-inch Air. It continues to be the best MacBook for the vast
majority of users. The 14-inch Pro is worth looking at gaming is important — though I’m still a long way off from recommending any Macs are pure gaming
machines. The 16-inch is the pick for those who really need to up their professional game, but still need some portability. For pure desktop power, the Mac
Studio and Mac Pro with the M2 Ultra is still king — until the M3 Ultra rolls out.

To state the obvious, the 16-inch MacBook Pro with M3 Max is the most powerful Apple laptop, ever. You’ll still get more performance out of the M2 Ultra in the
Mac Studio, but for most intents and purposes, this is the desktop of laptops. It’s big, heavy, expensive and powerful.
</item 79>

<item 80>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The HDR OLED model is what they would have released the first time around, if the technology had existed before 2022. The handheld market has evolved quickly —
in just over a year, the Steam Deck proved there’s widespread demand for handheld PCs, and its success helped drive chip makers and display manufacturers to
build hardware specifically for high-fidelity mobile play. This is great news for Valve and the Steam Deck, and also the other handhelds coming out of companies
like Ayaneo, ASUS, Ayn, Logitech, Retroid and Razer. Hell, maybe even Playdate will get an HDR OLED display one day. (Just kidding; Playdate is literally
perfect).

So, no, the HDR OLED refresh isn't the Steam Deck 2, but it is a welcome improvement on an already good device. The Steam Deck OLED is the facetuned,
photoshopped, spit-shined version of Valve’s handheld, and it features tangible, clever improvements.
</item 80>

<item 81>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Both Kuo and Gurman have indicated that will be the case.

Gurman pointed out that the 13-inch, 14-inch and 16-inch MacBook Pro all currently have extended shipping times on Apple's web store. That's often an indicator
that the company is winding down the supply of existing products. Furthermore, Gurman reported that Apple has been testing M3 Max and M3 Pro MacBook Pro models.
Those could now be ready for prime time.

However, Kuo doesn't expect Apple to have a huge inventory of new MacBook Pro units to sell this year. He previously didn't anticipate that Apple would start
selling M3-powered laptops before the end of the year due to limited supply of between 400,000 and 500,000 units. Unless demand drops, Kuo said supply may
remain tight until early 2024.
</item 81>

<item 82>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
They’re fairly comfy and get up to 10 hours of battery life beyond that.

Logitech G535

If you’re looking for a wireless headset, the Logitech G535 is back down to $80, which is about $25 below its average street price. This is an honorable mention
in our gaming headsets guide, as we like its lightweight design, Bluetooth support and agreeable, relatively well-balanced sound. It forces you to crank the
volume to reach a listenable level though, and its mic makes voices sound a little too thin. It also doesn't work with Xbox consoles. But if you really want a
wireless gaming headset for less than $100, it’s well worth a look.

Samsung Smart Monitor M8

The Samsung Smart Monitor M8 is down to just $500, which is $200 off its starting price (though it regularly sells for $600) and the lowest price we've seen
thus far.
</item 82>

<item 83>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The Max comes in both 14-core CPU/30-core GPU and 16-core CPU/40-core GPU flavors. Again, the one I am typing this on falls into the latter camp. That also
means 48GB of memory and 1TB of storage by default. It’s a $4,000 computer, as configured. If you want to bump the memory and storage up to 128GB and 8TB,
respectively, it comes to $7,200. That’s a pretty hefty increase from the base level 14- and 16-inch models, which run $1,600 and $2,500 to start.

Apple lowered the barrier of entry for the lowest end model, but — as ever — upgrades start to add up quickly. We’re talking about a real investment here for
you — or better yet, your company. It’s certainly a system that’s likely to last you a while.
</item 83>

<item 84>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
iPad Air

The base model of the latest generation of the iPad Air has an MSRP of $599 and is now down to $499, a price its hit quite a few times in 2023. This is the iPad
we recommend for most people because it’s speedy, has a great screen and works with current-generation accessories. It can act as a rather powerful
entertainment option for games and streaming, but is powerful enough to serve as a productivity device when paired up with a stylus or mouse and a keyboard. Now
that the M3 chip has been loosed upon the world, the iPad Air, which houses the M1 chip, is primed for an update, which will likely come next year (along with a
potential price increase).

iPad mini

For a more portable iPad experience, the iPad mini offers a bigger screen than your phone, but is barely as easy to carry around with you. It’s listed at $499,
but has dropped as low as $400 many times this year.
</item 84>

<item 85>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It packs a 10.9-inch LCD screen, a USB-C port, slim bezels, Touch ID built into the top power button, and the same M1 processor as the 2020 MacBook Air. It also
has support for both the second-generation Apple Pencil, Smart Keyboard Cover, and Magic Keyboard Cover. It dipped lower to $460 in July, but we still think
this is a solid deal.

iPad Pro Photograph: Apple

Apple's iPad Pro tablet (7/10, WIRED Review) packs incremental upgrades compared to its predecessor, but it's the best option if you want the ultimate iPad. The
large, 12.9-inch LCD screen comes equipped with ProMotion (which offers a 120-Hz screen refresh rate for smoother scrolling), Face ID, four speakers for better
sound quality, and more microphones to pick up your voice more clearly.
</item 85>

<item 86>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
It dropped to an all-time low of $750 for October’s Prime Day at Amazon and now Amazon and Best Buy are selling it for the same price. It’s the budget pick in
our guide to MacBooks and the top pick in our guide to budget laptops. Check out our review from when it first came out in which we praised its quick speeds,
excellent screen and good battery life.

Cyber Monday deals on Apple accessories

$100 Apple Gift Card + $15 Amazon credit

If you purchase an Apple gift card totaling $100 or more from the retailer, you can get $15 in Amazon store credit for no extra cost. Just use the code
APPLET5USA at checkout to see the offer.
</item 86>

<item 87>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$59 at Amazon

Storage for consoles and PCs

A massive 1TB SanDisk Extreme microSD card is now $89.99 $79.99 ($13 off) at Amazon. That can store a whole lot of games on a Steam Deck or Nintendo Switch.

Samsung Evo Select microSD card (512GB) $ 30 $ 40 25 % off $ 30 $ 30 $ 40 25 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $30 at Amazon

Western Digital WD_Black SN850X SSD $ 70 $ 180 61 % off $ 70 $ 70 $ 180 61 % off The WD_Black SN850X is one of the fastest M.2 drives around, with a sequential
read speed of up to 7,300 MB/s and a write speed of up to 6,600 MB/s.
</item 87>

<item 88>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Best Apple deals

AirPods Pro (second-gen) deals

If you own an iPhone or multiple Apple products, the second-gen AirPods Pro are probably your best bet when it comes to wireless earbuds. In comparison to the
base AirPods, the Pros offer better sound quality and feature active noise cancellation, not to mention seamless integration with iOS and a MagSafe-compatible
charging case.

In 2022, Apple launched a new pair of AirPods Pro with improved sound quality and better noise cancellation. They also include onboard volume controls and a new
MagSafe charging case, one that can beep if you ever misplace it thanks to its deeper Find My integration. The earbuds even come with an extra swappable tip for
smaller ears.

One year later, Apple released the updated AirPods Pro with a USB-C charging case. Along with USB-C support, the buds also offer an even more robust IP54 rating
for water and sweat resistance.
</item 88>

<item 89>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It has a little stand to prop it up, a short cord that goes out to an outlet, and four USB-C ports that output 100 watts each. It dipped lower to $90 back in
July, but this is still a great deal.

We've featured this deal a few times during previous shopping holidays. It's still a good one. This tablet stand is included in several WIRED guides, including
the Best iPad Accessories and the Best Work-from-Home Gear. The stand is lightweight, portable, and easy to use.

Apple Watch and Strap Deals

Read our Best Apple Watch and Best Apple Watch Accessories guides for more.

Apple Watch SE Photograph: Apple

If you don't need all the extensive capabilities that come with the Apple Watch Series 9, then the second-generation Apple Watch SE is a great option for most
people. It can still track important health and fitness features, and with the latest S8 chip, you'll also get the redesigned Compass app and Crash Detection.
</item 89>

<item 90>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
It lacks an always-on display and a few of the more specialized health sensors, like the blood oxygen app, but the fitness features and tracking data are
well-rounded, plus the notifications and integrations are particularly convenient for iPhone users.

Apple Watch Series 9

The new Apple Watch Series 9 is seeing a $70 discount that brings it to $330 at Amazon, Target and Walmart. That's a new low for the wearable that debuted
alongside the iPhone 15 back in September. The big change this time around is a new SiP (system in package) chip that allows for a Double Tap feature that lets
you tap your thumb and forefinger together to answer calls and more. It also allows for the onboard processing of Siri requests, making simple demands (like
starting a timer or a workout) happen faster.

The Series 9 has an always-on display and when paired with the Sport Loop is a carbon neutral product.
</item 90>

<item 91>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
More TV deals

43 to 55 inches

65 inches

70 to 86 inches

Laptop deals

Why we like it

The total discount on this HP laptop isn't the biggest rollback we've seen so far, but it's a deceptively good deal on an underpriced laptop. With an Intel Core
i5 processor, this business 2-in-1 will be more than capable of handling your day-to-day work (and after-work streaming and surfing). While supplies last, you
can get this device for under $500.

More laptop deals

Traditional laptops

2-in-1 laptops

Gaming laptops

Headphone/earbud deals

Why we like it

If you're not ready to make the switch over to USB-C just yet, the second-gen AirPods Pro with a Lightning port are a stellar buy at only $169 — it's their
lowest price to date. (For its part, Amazon has never put them on sale for less than $189.)
</item 91>

<item 92>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
You can, of course, spec them up the wazoo if you’re willing to pay more, as exhibited by the review unit Apple sent us of the 16-inch model, which cost an
eye-watering $7,199.

While these models are still quite new, versions that actual humans buy have begun receiving discounts. The 14-inch MacBook Pro in its base configuration with
the M3 Pro (11-core CPU / 14-core GPU), 18GB of RAM, and 512GB SSD is currently on sale for $1,749 ($250 off) at B&H Photo. A similar version with 1TB of
storage and a 12-core / 18-core M3 Pro is down to $2,149 (also $250 off) at B&H Photo. As for the base 16-inch MacBook Pro with the M3 Pro (12-core CPU /
18-core GPU), 18GB of RAM, and a 512GB SSD, it’s selling for $2,249 ($250 off) at Amazon and B&H Photo.
</item 92>

<item 93>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Apple has at least one more trick — or possibly a treat — up its sleeve this year. On October 30, the night before Halloween, the company is hosting another
event. This one is dubbed “Scary Fast,” which is a strong indicator that Apple will have some speedy new hardware to show off. Unusually, Apple is holding this
event in the evening. It starts at 8PM ET.

This year's iPhones and Apple Watches are out in the wild already, but Apple has a bunch of other product categories that it could focus on here. There's always
the chance that we might get iPad updates. But, if rumors are to be believed, Apple's focus during the Scary Fast event will be on Macs and a fresh batch of
chipsets to power them.

M3 chip

Apple won't be talking about speed advancements without having new hardware to discuss. That could all start with upgraded chipsets.
</item 93>

<item 94>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
But is that distinction really enough to make a difference?

The double tap algorithm has to be able to sort through a lot of noisy data to detect when you are — and aren’t — making the gesture. GIF by Amelia Holowaty
Krales / The Verge

Yes, according to David Clark, senior director of Apple Watch software engineering. “Because we’re on a purpose-built part of the processor, we’re not
contending with all the other things the CPU is doing at any given time,” says Clark. The result is the Series 9 and Ultra 2 are 15 percent more accurate at
detecting the double tap gesture, and the feature itself is much less power intensive.

I wouldn’t blame anyone for feeling skeptical. But there is an absurd amount of data that needs to be processed for double tap to work. At the most basic level,
the algorithm that detects the double tap gesture is trained on data from the accelerometer, gyroscope, and optical heart rate sensor collected from the wrist.
</item 94>

<item 95>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
I’ve had my Slice Micro for a few months, so I’m not worried about it dulling yet, but it is unclear if the blade is replaceable.

Headphone hanger

Kaitlin Hatton, audience manager

Anchor Pro under-desk headphone hanger $ 12 $ 15 20 % off $ 12 $ 12 $ 15 20 % off An under-desk dual headphone hanger that uses 3M adhesive for mounting and an
included Velcro strap to anchor a headphone cable. $12 at Amazon

I gave this a try for one of our TikTok videos, and it has not disappointed me yet. I use it to hold my Razer Kraken headset and some extra cords. It’s small
enough to remain out of the way but large enough to hold more than the headset itself. It has a pretty strong hold and doesn’t give, even as I raise my standing
desk up and down several times a day.
</item 95>

<item 96>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It sports drift-free Hall effect sticks and is compatible with PC, Nintendo Switch, and Android.

8BitDo Ultimate Bluetooth Controller $ 56 $ 70 20 % off $ 56 $ 56 $ 70 20 % off The 8BitDo Ultimate Bluetooth Controller comes with its own charging dock,
features remappable controls, and is compatible with the Nintendo Switch, Steam Deck, and Windows PCs thanks to its Bluetooth and 2.4GHz connectivity. Unlike
the 2.4GHz-only version, it features drift-free Hall effect sticks. $56 at Amazon (black)

The RGB-ified PowerA Spectra Infinity Enhanced Wired Controller for Xbox and PC is on sale at Amazon for $29.99 ($15 off). In addition to its colorful lights,
it’s one of the cheapest controllers around to sport hair trigger lockouts.

for Xbox and PC is on sale at Amazon for $29.99 ($15 off). In addition to its colorful lights, it’s one of the cheapest controllers around to sport hair trigger
lockouts.
</item 96>

<item 97>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It hits this low often, but it's a solid discount if you don't want to pay full price.

This stand often goes on sale during the holidays, but it's still a good deal. This tablet stand is included in several WIRED guides, including the Best iPad
Accessories and the Best Work-from-Home Gear. It's portable, lightweight, and easy to use.

This adapter dongle has a 60-watt USB-C port, USB-A, MicroSD slot, SD card slot, 3.5-mm audio, and 4K 60-Hz HDMI, and it’s sleek and compact. One of the nice
things about Hyper’s Apple peripherals is that they’re designed to blend in with your Apple devices, so this dongle comes in a space gray metal enclosure with
rounded edges that doesn’t look out of place or stick out like a sore thumb when plugged into your iPad.
</item 97>

<item 98>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
It has only been a year since the most recent iPad Pro debuted. Other than a few small tweaks, Apple only really swapped in the M2 in place of the M1. The next
iPad Pro will probably need more changes to make it more palatable for anyone who picked up the previous two models, which means Apple might need more time to
get it ready. If that's the case, the company might be content to give the iPad Pro a spec bump for the time being.

Other iPads could also get a refresh at the event, just in time for the holidays. We won't have to wait too long to find out either way. We'll have full
coverage of everything you need to know from the Scary Fast event at Engadget, so while you're waiting for Halloween trick-or-treaters to show up, slip into
your jammies, grab a mug of cocoa and join us on Monday evening.
</item 98>

<item 99>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The supply chain ultimately thought different(ly). What announcing the M3, M3 Pro and M3 Max at once affords the company, however, is options — though less so
for the M3-only iMac.

Between the 14- and 16-inch MacBook Pros, you’ve got all three configurations covered. Presumably an M3 Ultra is also on the way in the not-too-distant future,
but will almost certainly be confined to desktops like the Mac Studio, and Mac Pro, owing to the limitations of system architectures. Apple also recently shot
down rumors surrounding a 27-inch iMac. The 14-inch MacBook Pro can be configured with any of the three new chips, while the 16-inch is limited to just the Pro
and Max.

Apple sent us the 16-inch with the M3 Max. The company, understandably, likes to put its best foot forward with this stuff (so yes, it’s also the Space Black
model).
</item 99>

<item 100>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
With a 66 percent five-star review rating, it's got much to love: Including stunning 4K QLED resolution, adaptive brightness that adjusts to the lighting of
your room, the ability to project famous art or personal pics on it when not streaming anything, and, of course, that quintessential Alexa voice control.

More TV deals

43 to 55 inches

65 inches

75 to 85 inches

Laptop deals

Why we like it

MacBooks aside (which are all listed above in the Apple section), another stellar Cyber Monday laptop deal at Amazon is the lightweight Microsoft Surface Laptop
Go 3 for $599.99. This 25% discount drops the 2023 version to the regular asking price of our favorite budget laptop, the older Surface Go 2. Compared to the Go
2, the Go 3's Intel Core i5 processor is 12th gen versus the Go 2's 11th gen, harnessing better speeds and solid power for most everyday work or school tasks.
</item 100>

<item 101>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
This is also the lowest price we've tracked, yet.

If you're constantly working on the go, a portable monitor is a great way to get more screen real estate. This one from Mobile Pixels attaches to your laptop
screen using magnets (you'll have to be comfortable with sticking and leaving adhesive magnets on the back of your laptop) and connects via a USB-C cable.
Simply slide it out to reveal a 13-inch display. It adds some bulk and thickness to your laptop, but you can remove it when it's not in use.

We love this laptop stand for those who prefer working from your bed or couch. The stand's height isn't adjustable, but you have the option to raise the base to
position it at the best angle for typing, watching a movie on a tablet, or sketching. There's also extra space for your coffee mug and a small drawer for
storing knickknacks.

Twelve South StayGo Mini USB-C Hub Photograph: Twelve South

We've used this hub with iPads, but it's also great for MacBooks.
</item 101>

<item 102>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Have you tried typing in gloves? Not easy.

Apple describes the new color in the most Apple way possible, “The finish features a breakthrough chemistry that forms an anodization seal to greatly reduce
fingerprints.” The company hasn’t perfected the wholly fingerprint-proof surface, but the new finish does an excellent job keeping things to a minimum.

Camera

Both new Pro models are built around Apple’s Liquid Retina XDR display. The 14-inch sports 3024 x 1964 pixels to the 16’s 3456 x 2234 pixels — both come out to
a pixel density of 254 ppi. The 15-inch Air, meanwhile, has a 224 ppi density. The 16-inch system’s display is largely unchanged from the 2021 model. It has a
1000 nit sustained brightness and 1600 nit peak with HDR (high dynamic range) content. For SDR (standard dynamic range) content, however, brightness has been
bumped up from a 500 to 600 nits max.
</item 102>

<item 103>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
These are the best Cyber Monday Apple deals for 2023.

AirPod Cyber Monday deals

AirPods Pro (2nd gen, USB-C)

When Apple announced the new iPhone 15 and its conversion to USB-C charging, the company also revealed the second generation AirPods Pro with the same
connector. That version has dropped to $190 at Amazon and Target. They’ve gone or as low as $189 recently, so this is within a dollar of that price. Other than
the port, the hardware hasn’t changed so you’re still getting the earbuds we named the best pick for iPhone users in our guide. In addition to pairing well with
Apple’s handsets, the buds also offer one of the best transparency modes on the market along with solid ANC and richer fuller sound than the previous generation
Pros. The Lightning version is on sale for $169 at Walmart.
</item 103>

<item 104>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
That’s a whole lot of four-player co-op arcade brawling for not a lot of money.

Consoles, controllers, and accessories

Hallmark’s Nintendo Entertainment System Console Ornament is on sale for $16.16 (about $4 off) at Amazon. The tiny NES replica has a little copy of the Super
Mario Bros. in it, and when you press its power button, it lights up and plays the classic Mario theme with sound effects.

Microsoft Xbox Series X $ 400 $ 500 20 % off $ 400 $ 400 $ 500 20 % off The Xbox Series X is Microsoft’s flagship console, serving as its most powerful (and
biggest) option. While the Series S is aimed at smooth 1440p performance and takes a disc-less approach, the $500 Series X is focused on fast 4K gameplay.
</item 104>

<item 105>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
The GameSir G7 wired controller for Xbox and PC is on sale for $35.99 ($9 off) at Amazon. It’s a straightforward third-party gamepad, though it also has two
programmable rear buttons, clicky face buttons, and a paintable front shell that is attached with magnets.

for Xbox and PC is on sale for $35.99 ($9 off) at Amazon. It’s a straightforward third-party gamepad, though it also has two programmable rear buttons, clicky
face buttons, and a paintable front shell that is attached with magnets. Another nifty GameSir controller on offer is the T4 Kaleid, which is on sale for $33.59
($8 off). This is the first time the transparent wired controller with RGB lighting has gone on sale. It sports drift-free Hall effect sticks and is compatible
with PC, Nintendo Switch, and Android.
</item 105>

<item 106>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It doesn't pack as many ports as the version with the M2 Pro, but you'll still get two Thunderbolt 4 USB-C ports, two USB-A, an HDMI, a 10-gigabit Ethernet
connection, and a 3.5-mm headphone jack. It's dipped this low a few times before, but it's still a great deal.

This is our favorite external keyboard in our Best MacBook Accessories guide, especially if you're a fan of the Magic Keyboard on your MacBook and are looking
to fully replicate your setup. This one comes with a Touch ID button, which you can use to log in, authenticate for purchases, and download apps. It also has
the same function row keys as the M-series MacBooks, including playback buttons, a Mission Control Key, and a dedicated Do Not Disturb button.

With the ability to flex the stand up to 22 inches high, you can adjust this laptop stand depending on your setup—whether you’re using an external monitor or
working solely off a MacBook.
</item 106>

<item 107>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The front-facing camera is now on the landscape edge, which is much more convenient for video calls, though the tablet (for some reason) still only works with
the first generation Apple Pencil.

Apple M2 Mac Mini

Apple's M2-powered Mac Mini desktops are also discounted for Black Friday: The 256GB model has dropped to $500 at Best Buy, while the 512GB model is on sale for
$690 at Amazon with a clippable coupon. Though we expect an upgrade to the new M3 chip at some point over the next year, the current model is still a great
option if you want a speedy desktop that runs macOS. It earned a score of 86 in our review, and it has a headphone jack, a Gigabit Ethernet port, two USB-A
connectors, two Thunderbolt 4 USB-Cs and an HDMI 2.0 port.
</item 107>

<item 108>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
And critically, Microsoft has a habit of making its big blockbuster games available to play on Game Pass, for a monthly fee, on the first day they release.

Image source, EPA-EFE Image caption, Bethesda, which is owned by Microsoft, launched its new game Starfield in 2023 - but only on Xbox and PC

It's up to gamers to decide for themselves whether it's a better deal to buy the game or pay to access it.

But it is worth noting this concerned the UK regulator so much it made sure Activision Blizzard games couldn't be streamed exclusively on Xbox for 15 years.

That might be because Microsoft has form here - when the hotly anticipated Starfield came out in September 2023 to critical acclaim, it was available
exclusively on PC and Xbox, and playable on Game Pass from day one.

If games are still on PlayStation, what's in it for Microsoft?

Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.
</item 108>

<item 109>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Gurman suggests we'll see USB-C versions of the Magic Trackpad, Magic Mouse and Magic Keyboard at the event.

This makes a lot of sense. Apple ditched the Lightning port in all iPhone 15 models, while it started adopting USB-C on iPads several years back. The company
also recently unveiled an Apple Pencil that has a USB-C charging port. This change was prompted by European Union rules that require a standard charging port on
certain devices. Having the same port on all Apple devices and accessories will mean consumers have fewer types of cables to worry about.

iPad Pro

Nathan Ingraham / Engadget

While Gurman may have poured cold water on the idea, we can't disregard our hunch that we'll see at least one iPad at Apple's event. With the focus likely to be
on M3-powered products, the chances are that any new iPad will be of the Pro variety with one of those chips inside.
</item 109>

<item 110>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
This is the newer, faster version of one of our top picks in our Best Cheap Laptops guide. You're getting a newer Intel chip (13th gen i5), more RAM (16
gigabytes, a must-have with Windows 11), and a nicer IPS display all for the same price as the pick in our guide. Again, it's not a gaming rig, but it's fast
enough for everyday tasks like browsing the web and editing documents.

Photograph: Amazon

This is a good deal on an excellent controller, and the price extends to several different color options. Our favorite part about the DualSense controller is
the way the haptic feedback works. Rather than random rumbles, you'll feel directional and immersive feedback—almost like surround sound, but in a controller.

Nearly any monitor can be rotated to be a vertical monitor, and we love them for a work-from-home setup. However, the LG DualUp is made to be vertical and comes
with a wider aspect ratio (16:18) to accommodate its upright lifestyle.
</item 110>

<item 111>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
All color options are discounted. The Air is still the best iPad for most people at the moment, although we expect to see a fresh lineup with the latest
M-series processor debut early next year. However, if you want a new iPad immediately, the Air offers speedy performance, good battery life, a slim design and
Apple Pencil 2 support.

Apple iPad (10th gen)

The 10th-generation iPad is down to its lowest price ever at Amazon, Target and Best Buy. The 64GB model is just $349 for Black Friday in all four colors.
That's $100 off and $30 less than the previous low. We gave the revamped standard iPad an 85 in our review. Compared to the 9th-gen model, the new version
ditches the Home button and comes with a larger, 10.9-inch display.
</item 111>

<item 112>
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
</item 112>

<item 113>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
M2 Pro MacBook Pro

As for the 14- and 16-inch MacBook Pros from early 2023 with M2 Pro / Max processors, they’re still more than capable — they may even be a better buy than the
new models if you can find them at a steep discount.

For example, the base 14-inch MacBook Pro with an M2 Pro chip, a 512GB SSD, and 16GB of RAM is selling for $1,629 ($370 off) at Amazon, which is a new low price
that may not last very long. However, the 14-inch model with 1TB of storage, a 12-core M2 Pro CPU, and 19 GPU cores is down to $1,999 (a steep $500 off) at B&H
Photo. Now we’re talking!

Sadly, the situation isn’t quite as good for the 16-inch MacBook Pro with the M2 Pro.
</item 113>

<item 114>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
In general, you wouldn’t buy the Air for things like high-res media editing, though its M2 chip is still plenty powerful for everyday tasks.

If you do need more storage space, the 512GB model with 8GB of RAM is on sale for a low of $1,249. Variants with double the RAM are up to $250 off as well.
Meanwhile, the 13.6-inch MacBook Air isn’t discounted on Amazon, but it’s down to $899 at Best Buy. That’s $200 off the notebook’s list price.

Sony WF-1000XM5

Sony's WF-1000XM5 wireless earbuds went down to $278 for Prime Day and are still going for that price today. That's a $22 discount and their best price yet. We
think these are the best wireless earbuds on the market right now. Sony improved upon it's already remarkable buds with a more comfortable fit, better sound
quality and features likes adaptive sound and Speak-to-Chat.
</item 114>

<item 115>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
It’s just impossible to have that much content. So that content needs to come to the device in a very unique architecture where there’s very low latency,
there’s a lot of local 3D simulation, but at the same time, on the cloud, that content needs to load and connect very fast. And I think this architectural
inevitability of a 3D connection platform where we can go everywhere instantly is maybe what you’re thinking about or referring to. I would say, Apple, these
platforms, are very aware of this inevitable architecture for 3D and are actually very big supporters of it.

Andrew Melnizek: Hey. Andrew with The Verge. Last week, we saw some leaked internal emails from Microsoft’s Xbox CEO Phil Spencer, and he talked about the
future of AAA game publishing and development. It’s just really expensive. People have to take bigger bets to succeed, and it’s getting harder and harder.
</item 115>

<item 116>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
The focus of the M3 chips is enhanced graphical capabilities. Compared to the previous M1 chip, Apple asserts that the M3 renders at 2.5 times the speed and has
a CPU that is 30% faster. The event’s videos looked great (of course they did — they were produced by Apple), but one delightful quirk was that they were all
shot on iPhones, showing off that the phones are becoming more and more capable, even for professional work.

Magic Leap, an augmented reality hardware company, has replaced its CEO Peggy Johnson with Ross Rosenberg, marking the completion of its enterprise pivot.
Johnson joined Magic Leap in August 2020 and led the shift in business strategy. Her successor previously served as executive at Belden and First Solar, and
will now guide the company through its next period, as the company faces the daunting challenge of achieving profitability.

More from hardware land:

Is it a bird? Is it a plane?: Shield AI, a startup specializing in autonomous flying systems for the U.S.
</item 116>

<item 117>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It's pretty minimalist and only comes in black, but at this sale price that's all we need.

Earbud and Headphone Deals

Read our Best Wireless Earbuds guide for more.

AirPods Pro Photograph: Apple

The latest version of the AirPods Pro (9/10, WIRED Recommends) was just announced last month at Apple's hardware event and they're already on sale. These buds
are identical to the old pair on the outside, but they pack some changes internally. In addition to slightly improved sound, there are also new Adaptive Audio
features and a new Conversation Awareness mode (that turns audio down and lowers the sound of the background so you can hear someone talking to you). The
version with the Lightning port is currently out of stock, but who wants those anyway?

The Beats Studio Pro Wireless Headphones (7/10, WIRED Review) pack excellent calling and noise canceling, good sound quality, and fantastic wireless range. They
also offer a stable fit and compact design.
</item 117>

<item 118>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
The immediate reality is a bit of a mess and a little complicated, but this, Valve says, will be the Steam Deck line-up moving forward:

256GB Steam Deck LCD ($399)

512GB Steam Deck OLED ($549)

1TB Steam Deck OLED ($649)

As a result of the changes, the 64GB LCD Steam Deck (previously sold at $399) will drop to $349, and the 512GB LCD (previously $649) will drop to $499. Once
Valve sells through its inventory of both, those lines will be discontinued. Valve says it will continue to support all LCD models with software updates.

So, the long-term lineup starts at the same $399 price, which gets you the old LCD Steam Deck, but with 256GB of storage instead of 64GB. The new step-up model
costs $20 more at $549, but comes with an OLED display and the improvements outlined above, plus double the storage.
</item 118>

<item 119>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
The over-ear headphones may not offer all the bells and whistles you’d get with a pair of Sony’s premium noise-canceling headphones, but they offer decent ANC
and up to 35 hours of battery life.

The best tablet and laptop deals

2021 iPad (64GB, Wi-Fi) $ 249 $ 329 24 % off $ 249 $ 249 $ 329 24 % off Apple’s entry-level iPad from 2021 has a 10.2-inch screen, an A13 Bionic chip, and a
12MP front camera that supports Apple’s Center Stage feature. It’s also compatible with the first-gen Apple Pencil and the Smart Keyboard and is the only iPad
that still has a 3.5mm headphone jack. $249 at Amazon$249 at Walmart

The newer 10th-gen iPad is also on sale right now for $399.99 ($50 off) with 64GB of storage and Wi-Fi at Best Buy and Walmart.
</item 119>

<item 120>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The OLED screen makes for a fancier Steam Deck, but it’s the battery life (and some tweaks throughout the design to carve out more of it) that lets Valve’s new
handheld truly deliver on its promise of a portable gaming PC.

All the tiny, delightful improvements of Steam Deck OLED

Since the original Steam Deck launched, Valve has been improving the hardware through updates — its team estimates around 300 to date. That will continue with
both the Steam Deck OLED and the original Steam Deck, the latter of which will get a fresh BIOS update to align itself with some of the former’s upgrades. The
original device will see some battery life improvement; just don’t expect the OLED model’s jump of 30-50%.

Some changes — even smallish ones — demand new hardware. And so, alongside the big improvements, Valve has made a gaggle of minor physical upgrades with its new
iteration.
</item 120>

<item 121>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
Its M2 processor didn’t kick-start a revolution like the M1 generation, but it’s a great performer for any user outside of more demanding creatives.

It does have some slight downsides, like slower storage in the base 256GB configuration and a notch cutout in its otherwise excellent screen. But even so, there
hasn’t been a more travel-friendly laptop offered by Apple since the days of the polarizing 12-inch MacBook, and this one’s good enough to be the No. 1 laptop
we now recommend in our buying guide.

The newer 15-inch MacBook Air with M2 is a lot like a blown-up 13-inch Air, and judging from our glowing review, there’s nothing wrong with that. Like its
smaller counterpart, it has an M2 chip, two Thunderbolt 4 / USB-C ports, MagSafe charging, and its base model comes with a 256GB SSD and 8GB of RAM.
</item 121>

<item 122>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The redesigned M2 version of the MacBook Air has been with us for a bit — there’s now even a 15-inch M2 Air — but the 2020 version with an M1 processor and
fanless design remains in the lineup as the budget option. For many people, the M1 Air still ticks the right boxes when it comes to performance and price, even
if it’s long enough in the tooth to have been fully dethroned in our guide to the best laptops.

The base MacBook Air with the M1 chip comes with 8GB of RAM and 256GB of storage. It typically sells for $999, but Amazon and Best Buy are currently discounting
it to $749.99 ($250 off), matching its lowest price. The M1 Air may be a few years old now but it’s still hard to beat in terms of value — especially when it
comes to everyday performance and battery life.
</item 122>

<item 123>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

There are still a handful more hours of Cyber Monday, so if you're searching for deals on Apple devices, you're in luck. Many of these deals started well before
Black Friday, and all but a few are still live. Whether you need an iPad for couchside entertainment, or even productivity, or a new pair of AirPods Pro for a
gift, this is a great time to shop. Surprisingly, Apple's latest products like the M3 MacBook Pro and the Apple Watch Series 9 are included in the discounts. If
something catches your eye, you may want to click "add to cart," as we expect many of these deals to expire before tomorrow hits. These are the best Cyber
Monday Apple deals for 2023.
</item 123>

<item 124>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
iPad Air

The base model of the latest generation of the iPad Air has an MSRP of $599 and is now down to $499, a price its hit quite a few times in 2023. This is the iPad
we recommend for most people because it’s speedy, has a great screen and works with current-generation accessories. It can act as a rather powerful
entertainment option for games and streaming, but is powerful enough to serve as a productivity device when paired up with a stylus or mouse and a keyboard. Now
that the M3 chip has been loosed upon the world, the iPad Air, which houses the M1 chip, is primed for an update, which will likely come next year (along with a
potential price increase).

iPad mini

For a more portable iPad experience, the iPad mini offers a bigger screen than your phone, but is barely as easy to carry around with you. It’s listed at $499,
but has dropped as low as $400 many times this year.
</item 124>

<item 125>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
Apple sells MacBooks equipped with its own M-series chips in a wide range of sizes and price points. The offerings start with the 13-inch MacBook Air from 2020
at $999 and go all the way up to the latest 16-inch MacBook Pro starting at $2,499. But finding a deal on a current Mac with an M1, M2, or even the new M3 chip
— as well as the higher-end M3 Pro and M3 Max — is actually not that difficult.

While Macs may not experience perpetual discounts, it’s not uncommon to see various current models discounted by as much as $400. Alternatively, purchasing
refurbished options directly from Apple is another way to save money without as much waiting for the changing winds of deals to blow your way. Apple’s
refurbished store provides a one-year warranty on all products and generally offers discounts of up to 15 to 20 percent off the price of a new unit.
</item 125>

<item 126>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Each one has different iPad compatibility with iPads. While that part is confusing, the pencil itself is rather elegant and one of the best accessories for your
iPad. The 1st gen pencil is on sale for $73 at Amazon, while the 2nd generation stylus is down to $89. The USB-C model has an MSRP of $79 but is down to $71 at
Amazon.

Apple TV 4K

The Apple TV 4K is our favorite premium streaming device and is currently $125 at B&H Photo. That's not a huge discount, but the streaming box rarely goes on
sale. We gave it a 94 in our review because it’s fast, has an excellent Siri remote and integrates seamlessly with Apple’s overall ecosystem. Navigation is
clean and easy to use, plus the device can stream in 4K, HDR and Dolby Vision.
</item 126>

<item 127>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The Ultra, for example, is for all in intents and purposes, two Maxes stitched together. There are other factors at play as well, like the fact that Mac Studio
and Mac Pro do a better job with heat dissipation, while the MacBook Pros are more equipped than the fan-less Airs, which throttle performance more quickly due
to heat.

There are still a handful of ways, however, that even the baseline M3 will outperform the M2 Ultra. Two clear instances are ray tracing and mesh shading, which
were previously software-accelerated.

With Blackmagic Disk Speed, which measures SSD performance, the 16-inch Pro scored 6367 write and 5057 read speeds, vs. the Mac Studio’s 6648/5716. Running
Geekbench 6, the system scored 3149 on the single-core test and 21269 multi-core. That’s a nice bump over the M3 iMac’s 3024/11810.
</item 127>

<item 128>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
When asked about the potential for future hardware — like a return of the Steam Machine or an updated Steam Controller — there were no firm updates, but there
does seem to be something happening. Griffais agreed that enabling the Steam Deck to work as a hybrid living room console was a "side goal" of the team, and
noted that everything Valve does to improve SteamOS will benefit other devices. Coomer added that Valve is still working internally on "a bunch of controllers
and prototypes." If SteamOS is being used on larger displays, the team would want to augment that experience with better input options. "We don't have any
announcements on that front, but it's why we're building prototypes and thinking about the future there," Coomer said.

The Steam Deck OLED will be available to order on November 16th at 1PM ET. Valve expects units to begin shipping as soon as orders start to roll in. The updated
pricing on the existing LCD models is already in effect.
</item 128>

<item 129>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
It’s a lot to get through, as always — so we won’t delay. But first, a reminder to sign up here to receive WiR in your inbox every Saturday if you haven’t
already done so.

Most read

OpenAI throws a dev day: OpenAI hosted its first-ever developer conference on Monday, and the company had a lot to talk about. Some of the more notable items
announced were tools to create custom “GPTs” (i.e., domain-specific chatbots), new text-to-speech models, an API for the text-to-image model DALL-E 3, and an
improved version of OpenAI’s flagship model, GPT-4, called GPT-4 Turbo.

Mac attack: Brian reviewed Apple’s new 16-inch M3 Max MacBook Pro and the M3 iMac 24-inch.
</item 129>

<item 130>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

It appears, at first glance, that Valve cribbed from Nintendo’s playbook with the Switch OLED, for which Nintendo upgraded the device’s screen but not its guts.
In terms of raw power, the Steam Deck OLED is identical to the original Steam Deck. Valve says this synchronicity is meant in part to continue to provide
developers with a single goal when optimizing their games — though it promises that the Steam Deck 2 (which the company hopes to release in two to three years)
will have a generational power leap.

For those who haven’t tried a Steam Deck, though, I wouldn’t wait for its sequel. Because while Valve hasn’t upped the horsepower, it has improved practically
everything else.
</item 130>

<item 131>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
That's not a huge discount, but the streaming box rarely goes on sale. We gave it a 94 in our review because it’s fast, has an excellent Siri remote and
integrates seamlessly with Apple’s overall ecosystem. Navigation is clean and easy to use, plus the device can stream in 4K, HDR and Dolby Vision.

Mac Mini M2

The base model of Apple diminutive desktop computer, the Mac mini, is currently on sale for $100 off for Cyber Monday at Amazon, B&H Photo, Best Buy. It earned
an 86 in our review because it packs a lot of processing power, using the same M2 chip as the two current-model MacBook Airs — but it’s much cheaper than either
laptop. If you need a little more storage, you can get it with 512GB of SSD for $699 at B&H Photo.

Your Cyber Monday Shopping Guide: See all of Yahoo’s Cyber Monday coverage, here.
</item 131>

<item 132>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The best (and only) deal available right now on the creator-friendly laptop is at Amazon, where you can grab the base M2 Pro model for $2,299.99 ($200 off) with
512GB storage. That’s not great, but hopefully we see better deals before the laptop is no longer available new.

M1 Pro and M1 Max MacBook Pro

For now, the older 2021 MacBook Pros can occasionally be had for some steep discounts that actually make a two-generation-old laptop still worth considering.
You’re unlikely to find any base models still kicking around, but if you want a souped-up configuration on the cheap, you may be in luck.

The 16-inch MacBook Pro from 2021 with 16GB of RAM and an expanded 1TB of storage is available at B&H Photo for $1,799 ($900 off).
</item 132>

<item 133>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Check out our guide to iPads here.

MacBook Cyber Monday deals

MacBook Pro (14-inch, 2023, M3)

The base model, 14-inch MacBook Pro with the new M3 chip just came out in October but is $150 off for Cyber Monday. After testing the new chip, we think the
base model with 8GB of RAM may quickly get bogged down. If it's within your budget, we recommend the model with 16GB of RAM, which is $150 off at B&H photo. And
if you upgrade to a model with the M3 Pro chip for an even speedier experience — you'll get a $200 discount as it's down to $2,199 at B&H Photo. We gave the new
M3 MacBook Pros an appreciative review and named them the best option for creatives in our buyer’s guide.
</item 133>

<item 134>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
Other improvements include support for both Wi-Fi 6E and Bluetooth 5.3, together with a new antenna array that will give a better experience when using both at
the same time. There’s also a reworked power supply (it has a logo now!) with a longer 2.5m cable that will charge the OLED model from 20 to 80 percent in “as
little as 45 minutes.” The thumbsticks have also been made 1mm taller, and the touch pads' haptics are slightly sharper.

Valve

The Steam Deck OLED starts at $549, and will replace all but the entry-level model in the range.
</item 134>

<item 135>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
GPU updates were the centerpiece of the news for several reasons. One is a feature the company calls Dynamic Caching. Apple writes,

With Dynamic Caching, only the exact amount of memory needed is used for each task. This is an industry first, transparent to developers, and the cornerstone of
the new GPU architecture. It dramatically increases the average utilization of the GPU, which significantly increases performance for the most demanding pro
apps and games.

More simply put, the idea is allocating just the right amount of local memory to a given task. It’s something Apple has been working on for a while. The other
two additions should be more familiar for anyone who’s spent time behind a game controller. The first is ray tracing, a feature designed to bring added realism
to the gaming experience, though more accurate depictions of lighting and reflections.

That feature is now hardware-accelerated, along with mesh shading. The triangle computer shader makes processing complex geometrical images more efficient.
</item 135>

<item 136>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
We're past the point of the year when Microsoft would normally announce a refresh, but the current model should still be useful if you're coming from an older
Surface Pro that's in desperate need of an upgrade.

Lenovo IdeaPad Flex 5i Chromebook Plus

Lenovo's IdeaPad Flex 5i Chromebook Plus is on sale for $379 at Best Buy, which is $120 off its list price. This is the most recent version of the top pick in
our Chromebook buying guide: Its 14-inch, 1,920 x 1,200 IPS touchscreen is good for the money, it's plenty fast for the kind of web browsing and light work
you'd do with Chrome OS and both its keyboard and trackpad are comfortable. This model comes with a Core i3-1315U processor, 8GB of RAM, 128GB of eMMC storage,
one USB-A port, two USB-C 3.2 ports and a microSD card slot.
</item 136>

<item 137>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
This thing is a beast — in pretty much every sense. It’s a big, heavy, powerful system, with a bright display, massive battery life and impressive power under
the hood. After opening the box, I immediately ported all the contents over from the 15-inch Air I’ve been using daily for several months now, but still, the
16-inch MacBook Pro feels like a different species.

Each has their place. I’m hopping on another cross-country flight tomorrow, and I’m planning to leave the 16-inch Pro at home. This is due partially to an
ongoing back injury, but frankly, for as good as the Pro’s battery life is (very good, for the record), the Air is a much better travel companion. It’s thin,
it’s light, it has more than enough processing power for 95% of the things 95% of people need, and it won’t wrestle you for the arm rest.
</item 137>

<item 138>
14 Best Deals: TVs, Keyboards, Mice, Chargers, and Earbuds (Wired, 2023-10-19T15:56:15+00:00)
It's designed for gamers, but it's also useful if you spend a lot of time with creative tools like DaVinci Resolve, Premiere, Blender, Cinema 4D, and other
high-end media-production tools.

Roccat Vulcan II Mini Photograph: Best Buy

This is one of our favorite keyboards, with twice as many LEDs as usual. Specifically, it has two LEDs per switch, giving it cosmetic benefits like smoother
color animations and the occasional functional benefit, like the ability to indicate when a mute toggle is enabled.

Click the coupon button to see the discount at checkout. This keyboard is specifically great for fans of the NumPad. It's made of high-quality plastic and has
hot-swappable switches, and it comes with satisfying tactile switches. This deal is pretty modest, but this keyboard rarely goes on sale, so it's worth taking a
look.

Gaming Mice Deals

SteelSeries Prime Wireless Mouse Photograph: SteelSeries

This mouse is our top pick overall for gaming mice.
</item 138>

<item 139>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
The Lightning version is on sale for $169 at Walmart.

Read our full review of the Apple AirPods Pro (2nd Generation)

AirPods Max

The over-ear AirPods Max are normally far too expensive for us to recommend. But now they're down to $450, which is a new low price and $30 cheaper than Prime
Day in October. You can get the deal at Amazon or Best Buy. They're $519 at B&H Photo. They are well-designed, comfortable, and implement all of the helpful
Siri integrations. We also like the great noise cancellation and Spatial Audio. While they’re a little heavy, the fit is still comfortable and the on-device
controls, while unique, are simple and “a joy to use.”

Here's our full review of the AirPods Max.

AirPods (3rd gen)

The third generation AirPods with the Lightning charging case are down to $140 at Amazon and Target.
</item 139>

<item 140>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
They carry a list price of $169 but often sell for closer to $150, so this is $10 off the usual. These non-Pro AirPods came out in 2021 and got a review score
of 88 from us. They pair quickly with iPhones and are a good complement to Siri’s helpfulness. They don’t have ANC however — you’ll need to go for the AirPods
Pro for that feature — but they do have Adaptive EQ which monitors and adapts sound in real time. The fit is comfortable and they’re water-resistant so they can
handle workouts or the weather.

MacBook Black Friday Day deals

MacBook Pro (14-inch, 2023, M3)

The base model, 14-inch MacBook Pro with the new M3 chip just came out in October but is already$150 off for Black Friday. After testing the new chip, we think
the base model with 8GB of RAM may quickly get bogged down.
</item 140>

<item 141>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
Aesthetics aside, it's also a fairly well-rounded case. The cutouts are all accurate, the buttons are great, and it comes with MagSafe support. We tested this
case with the iPhone 14, but this one is for the iPhone 15 Pro Max.

Photograph: Apple

Apple AirTags are our favorite Bluetooth trackers for iPhone users. This isn't a crazy sale, but getting these in a bundle of four means you can keep track of
every set of keys, your luggage for a trip, or even your kids' backpack all at once.

Those with an iPhone 14 or earlier can never have too many Lightning cables. These cables from Nomad are durable, available in different lengths, and come with
the choice between USB-C and USB-A for the other end.

Retailer Sale Pages
</item 141>

<item 142>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Black Friday and Cyber Monday may be in the past, but some sales are still hanging around (although maybe not for long). For more leftover deals we recommend
across all categories, be sure to check out the rest of the Cyber Monday still available here.

Every month or so, we like to ask our staff about their favorite stuff — whether it’s pet toys, travel aids, kitchen gadgets, or straightforward tech. And the
results are usually very different, very interesting, and a lot of fun.

In celebration of the annual post-Thanksgiving sales, we looked through some of our recent “favorites” articles and found deals on a lot of the tech, kitchen
tools, travel aids, and pet toys we like. We thought we’d list a few in case you’ve read about them in the past and thought, “Well, that sort of sounds good,
but it’s a bit pricey.”
</item 142>

<item 143>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Here are the best deals from Prime Big Deal Days that you can still get right now.

Samsung Galaxy Watch 6

The new Samsung Galaxy Watch 6 went down to $269 for October Prime Day and it's still on sale. That's lowest price we've seen since it came out a few months
ago. You can't get a better smartwatch than this one if you have an Android phone (bonus points if you have a Samsung phone), and it's smaller and lighter than
previous versions. Samsung brought back the spinning bezel on the Classic version, which is which makes the software's UI easier to navigate, plus it has
improved performance and updated health and fitness tracking tools.

Apple MacBook Air M2 (15-inch)

Photo by Nathan Ingraham / Engadget Apple MacBook Air (15-inch, M2) $1,049 $1,260 Save $211 The MacBook Air is the top pick in our guide to the best laptops,
and this deal brings the entry-level 15-inch model back down to the best price we've seen.
</item 143>

<item 144>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
It’s not the best value at its standard going rate, but for $60, it’s hard to do better.

Amazon Fire 11 Max

The Fire Max 11 is Amazon’s largest and most performant tablet, with an 11-inch 2,000 x 1,200 resolution display, an aluminum frame, a respectable octa-core
processor and 4GB of RAM. It has the same software limitations and lock-screen ads as any other Fire slate, so it’s a tough sell at its usual $230, but now it’s
on sale for $150, which matches its all-time low. If you already use a bunch of Amazon services and don’t want to shell out for an entry-level iPad, it's a big
upgrade over the Fire HD 8 — just don’t expect to get any real work done with it.
</item 144>

<item 145>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Still, if you're set on a Fire tablet and you want a big display, this isn't a bad deal.

Best Prime Day Laptop and Accessory Deals

MacBook Air Photograph: Apple

The 2023 MacBook Air (8/10, WIRED Recommends) is one of our favorite laptops this year. It has an excellent six-speaker sound system, a 1080p front-facing
webcam, and a 10-core variant of the M2 processor the previous year's model came with. It's blazingly fast for most normal work and can even handle some light
video editing and other heavier tasks.

This is last year's 13-inch MacBook Pro (7/10, WIRED Review) with the M2 chip and Touch Bar. It has the same processor that's in the new MacBook Air (our top
pick for most people) and doesn't offer any major hardware upgrades except for a fan, which allows the processor to get a little warmer and eke out more power
over a longer period of time.
</item 145>

<item 146>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Backbone says the USB-C models will work with Apple’s new iPhone 15 lineup as well.

Crucial MX500

The Crucial MX500 internal drive is on sale for $46 right now. It's been an Engadget favorite for a while thanks to its sequential read speeds of 560MB/s and a
standard 2.5-inch design that should make it easy to swap in for your desktop's or laptop's used-up drive.

Your October Prime Day Shopping Guide: See all of our Prime Day coverage. Shop the best Prime Day deals on Yahoo Life. Follow Engadget for Prime Day tech deals.
Learn about Prime Day trends on In The Know. Hear from Autoblog’s experts on the best Fall Prime Day deals for your car, garage, and home, and find Prime Day
sales to shop on AOL, handpicked just for you.
</item 146>

<item 147>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Microsoft Surface Pro 9

A configuration of Microsoft's Surface Pro 9 with an Intel Core i5-1235U processor, 16GB of RAM, a 256GB SSD and Microsoft's Surface Pro Keyboard is on sale for
$1,000 at Best Buy. That's $540 off Microsoft's list price. If you don't need the keyboard, a variant with a faster Core i7-1255U chip is down to a new low of
$1,097 at Amazon, Microsoft, B&H and other retailers. That's roughly $200 off the config's usual street price. Another Core i7 model with 512GB of storage is on
sale for $300 more.

In any event, the Surface Pro 9 tops our guide to the best 2-in-1 tablets. While its 12th-gen chip is about to be two generations old, this is still the device
to get if you want the functionality of a laptop in the slim, touch-enabled design of a tablet.
</item 147>

<item 148>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It's also on sale for $1,449 ($250 off).

The M1-powered MacBook Air (9/10, WIRED Recommends) came out in 2020, but it's still one of the most powerful laptops you can buy for this price. It remains our
favorite budget MacBook to recommend. You'll get great performance and battery life (it'll easily last a full workday), an improved keyboard, and a lightweight
chassis that's great for travel. It's worth mentioning, however, that it frequently goes on sale for this price.

Mac Mini Photograph: Apple

The Mac Mini (9/10, WIRED Recommends) is a powerful, compact desktop. All you need to do is plug it into a monitor, pair it with your keyboard and mouse, and
you're good to go.
</item 148>

<item 149>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
It clears hard and carpeted floors well, and it automatically returns to its base once a cleaning job is finished so it can recharge.

Razer Basilisk V3

The Razer Basilisk V3 is down to $44, which is a few bucks more than its all-time low but still $6 less than its usual street price. This is the “best for most”
pick in our guide to the best gaming mouse, as its sturdy shape should be comfortable for each grip type and all but the smallest hands. (Provided you’re a
righty.) It has 11 customizable buttons, including a “sensitivity clutch” for more precise aiming, and its thumb wheel supports both left-right tilt and a
faster free-spin mode. That wheel is somewhat noisy, and the whole thing is too heavy for competitive-minded players, but it still tracks accurately and glides
smoothly.

Samsung Pro Plus microSD

The Samsung Pro Plus microSD card is on sale for $20 right now.
</item 149>

<item 150>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Nothing is more frustrating than buying a new pair of headphones, an OLED TV, or a backpack just to find out that you could have gotten it for a lot cheaper
somewhere else. In order to keep customers happy — and prevent them from going elsewhere — many retailers offer price-matching policies where they promise to
match a lower price you’ve found elsewhere. That’s information that could come in handy now that Black Friday and Cyber Monday are just around the corner.

What follows are the price-matching policies for a variety of major retailers. There are a few things to make note of here. First, all price-matching policies
have a number of rules attached to them. We’ve summarized some of the rules here, but you’d be advised to go to the links that we’ve provided and read the
policy carefully. Second, and logically enough, retailers that serve as marketplaces for other sellers, such as Costco, don’t have price-matching policies.

Lastly, there are always exceptions to the rules.
</item 150>

<item 151>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
You can see a pattern emerging. The M3 Max outperforms the M3 on everything (no surprise there) and the M2 Ultra on several single-core tests, while often
coming within spitting distance with some of the multi-core tests.

With GeekBench 6 Metal, which tests GPU performance during complex tasks, the M3 Max scored an average of 153273. That’s a nice increase over the M2 Max’s
131883 average, while still getting trounced by the M2 Ultra’s 208584. AMD’s cards still best even the top-performing Apple chips by a good margin, with the
Radeon RX 6900XT scoring 242924.

Relative to its own family of chips, the M3 Max is doing impressive things, given that the M2 Ultra tops out at a 24-core CPU, 76-core GPU and 32-core neural
engine. The Mac Studio’s large body and airflow system are also much more equipped to dissipate heat, when compared to the MacBook Pro’s compact profile.
</item 151>

<item 152>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The latter model also features an expanded port selection, from two USB-C ports to four. It’s almost like getting an M2 Pro-powered MacBook Pro 14 but in
desktop form. However, keep in mind that buying any Mac Mini means you have to provide your own mouse, keyboard, and monitor.

Right now, the base M2 Mac Mini is selling for a new all-time low of $479 ($120 off) at Amazon and B&H Photo, while the M2 Pro version is selling for a
respectable $1,149 ($150 off) at B&H Photo. The M2 Mac Mini remains a great value for a desktop computer, with the M2 Pro version functioning like a baby Mac
Studio for much less.

Related The best thing about my Mac Studio is its mustache
</item 152>

<item 153>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
There's also a 13-inch/14-inch version for those who have smaller MacBooks or want a sleeve for their iPads.

Speck’s Smartshell case has the proper cutouts for ports and rubberized feet to keep your machine in place. You can throw it in your backpack, tote, or duffle
bag without worrying about damaging your machine. We tested it with the 14-inch MacBook Pro but it’s also available for a wide range of MacBook models. It’s
worth noting, that the hardshell isn’t scratch-resistant (despite Speck’s claims)—we’ve noticed a few scrapes on ours here and there, but it’s not too
noticeable.

This keyboard is a runner-up in our Best MacBook Accessories guide. It mimics the MacBook keyboard with a Do Not Disturb key, and the ability to program the
function row key with Apple's own apps like Final Cut Pro, Photos, Safari, and more, using the Logi Options+ app—in addition to other Mac-specific shortcuts.
</item 153>

<item 154>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
But it differs by having a larger, 15.3-inch notched screen with 2880 x 1864 resolution, six speakers instead of four, a 10-core GPU that costs extra on the
13-inch, and a higher starting price of $1,299. Bumping up to a larger, faster 512GB of storage will run you $1,499.

Surprisingly, the 15-inch M2 Air started receiving some discounts even before it shipped, which let early adopters save between $50 and $100. As of right now,
you can get it $300 off by ordering it at Amazon or Best Buy, where it’s currently selling for $999. The expanded 512GB model is also $300 off at Best Buy,
selling for $1,199.

The best MacBook Pro deals

The MacBook Pro line is once again in a transitional phase.
</item 154>

<item 155>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Read our review of the new MacBook Pros with the M3 chip

MacBook Air (15-inch, 2023, M2)

The 15-inch MacBook Air arrived in June and added a little more screen real estate to an already great machine. It’s down to $1,049 for Cyber Monday at Amazon
and Best Buy. That’s the same as the all-time low it’s hit a few times these past couple of months. In addition, it's $200 off at B&H Photo. We gave it a 96 in
our review and liked how the bigger screen let you get the most out of the M2 processor.

Now that the M3 MacBook Pros have arrived, we’re guessing Apple will come out with M3-enabled Air models in 2024. Still the M2 has plenty of processing power
and will serve you well as both a casual machine for playing games and watching shows, but can also hold its own with productivity tasks.
</item 155>

<item 156>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Its 10.2-inch display remains a step up from cheaper slates, its A13 Bionic chip is plenty fast for casual media consumption and its battery still lasts around
10 hours per charge. Most importantly, it's the cheapest route into Apple's huge app library, customer support and years of software updates. If you need more
storage space, the 256GB model is also down to a low of $380.

Apple AirTags

A four-pack of Apple’s AirTags have dropped to $80, which is just about $5 more than the pack’s record-low price. If you’re unfamiliar, AirTags are small
Bluetooth trackers that you can keep in your bag or luggage or attach to items like your keys so you can keep track of their location. The only catch is that
these only work with Apple devices as their host device, so Android users will have to pick a tracker from another brand to get similar benefits.
</item 156>

<item 157>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
The Lightning version is on sale for $169 at Walmart and $185 at Verizon.

Read our full review of the Apple AirPods Pro (2nd Generation)

AirPods Max

The over-ear AirPods Max are normally far too expensive for us to recommend. But now they're down to $450, which is a new low price and $30 cheaper than Prime
Day in October. Get the deal at Amazon or Best Buy. They're $519 at B&H Photo. They are well-designed, comfortable, and implement all of the helpful Siri
integrations. We also like the great noise cancellation and Spatial Audio. While they’re a little heavy, the fit is still comfortable and the on-device
controls, while unique, are simple and “a joy to use.”

AirPods (3rd gen)

The third generation AirPods with the Lightning charging case are down to $140 at Amazon, Target and Best Buy.
</item 157>

<item 158>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The Steam Deck OLED now includes a Wi-Fi 6E radio (great if you have a modern router and connection to make use of it) and a dedicated Bluetooth module, which
allows for improved audio quality with wireless headphones, the option to wake the Steam Deck from a controller, and the capability to connect many Bluetooth
controllers for multiplayer. The haptics are noticeably improved, with a wider frequency range. And the touchscreen is markedly better — it’s responsive to the
point where I don’t feel the need to plug in a USB-C keyboard anytime I need to type a few words.

A review for spec specifics If you’re the sort of person who likes the nitty-gritty technical details of screens and batteries, we also recommend reading The
Verge’s review.

Valve also claims that the Steam Deck OLED is more repairable, which, mercifully, I didn’t have the need to test for myself. (Parts will once again be sold
through iFixit.)
</item 158>

<item 159>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
As has been the case for many years now, the Apple Watch is an excellent fitness companion, offering comprehensive health and activity data. It also happens to
be our favorite smartwatch for most people.

Read our full review of the Apple Watch Series 9

Apple iPad Cyber Monday deals

iPad (10th generation)

The tenth generation iPad is on sale for $349 at Amazon, Best Buy and Target, which is $100 off the list price. It has often sold for $399 lately so this is
still $50 off the typical street price. We don’t think it’s a wild improvement over the previous generation, though it does orient the camera to the landscape
edge, which is much better for video calling. The USB-C charging is more modern than the Lightning connector on the 9th gen iPad, but for some reason this model
still works with the first generation Apple Pencil (even though the slate came out after the second-gen stylus).
</item 159>

<item 160>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
We recommend the M3 for anyone who wants some of the Pro features but doesn't want to drop almost $2,000 to get it.

This MacBook Pro (9/10, WIRED Recommends) is less than a year old, but we only recommend it if you can find it for under $1,800. It packs all the same features
as the latest version and the M2 Pro is more than capable of handling graphically demanding and intensive tasks. This is also the lowest price we've tracked for
this specific configuration.

This M3 Pro MacBook Pro is similar to the other model that's on sale. It just has a larger screen, a more powerful CPU, and slightly better graphics. Apple's
brand-new M3 chips are available in three different MacBook tiers—the M3, M3 Pro, and M3 Max (9/10, WIRED Recommends). They're all included in our guide to the
Best Laptops.
</item 160>

<item 161>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Valve Valve Steam Deck OLED SCORE 89 Engadget 89 Critics - Not yet scored N/A Users - Not yet scored N/A Pros Improved battery life

Bright and smooth visuals

Better thermals

Feels less top-heavy

Long charging cable Cons Still ridiculously large

Seriously it’s so big

Valve Valve Steam Deck OLED This isn't the Steam Deck 2 some are waiting for, it's just a welcome improvement on an already good device. $549 at Steam

OLED screen

The HDR OLED display looks fantastic. It features a wider P3 color gamut, pure blacks and a peak brightness of 1,000 nits, compared with the original max of 400
nits. In action, this means the screen’s bezels meld with the black of any game, creating a more polished frame for retro aspect ratios and providing room for
higher-contrast colors. The screen on the new model doesn’t support variable refresh rates (VRR), but it now tops out at 90Hz, while the original could only hit
60Hz.
</item 161>

<item 162>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
That could all start with upgraded chipsets. It's been nearly 17 months since Apple's M2 system on a chip (SoC) debuted. With many manufacturers having an
annual cadence for their chipsets, it may be time for Apple to move onto the next generation. (No, shoving two M2 Max chips together isn't quite the same
thing.) For what it's worth, the M2 series debuted 19 months after the M1. So, if Apple announces the M3 at the Scary Fast event, the latest SoC would be
arriving after a similar period of time.

Apple analyst Ming-Chi Kuo has suggested that "M3 series MacBook Pro" will be the focus of the event, indicating that the company will have more than one new
SoC to reveal. As such, there's a chance that we could see an M3 Pro and maybe even an M3 Max during the Scary Fast showcase.
</item 162>

<item 163>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
On the flip side, the Enhanced Wired Controller comes with a two-year warranty, which is twice as long as pricey options like Microsoft’s Elite Series 2 offer.

Related PowerA is adding the wrong kind of wireless to its wired Xbox controller

PowerA offers a whole lot of bang for your buck with the Enhanced Wired Controller if you’re on a tight budget. It also now sells the Advantage Wired
Controller, which is essentially a newer version of the Enhanced Wired Controller with USB-C and hair-trigger lockouts. The Advantage could be a shoo-in to
dethrone the Enhanced Wired as the best budget controller, but at $37.99, it can’t yet match the Enhanced Wired’s near-perpetually discounted price.

If you have Elite controller tastes but a standard controller budget, the PowerA Fusion Pro 3 is a fine alternative if you don’t mind that it’s wired. It looks
a bit like the Microsoft Elite Series 2, complete with four rear buttons, trigger lockouts, and rubberized grips, but costs much less.
</item 163>

<item 164>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The updated display is the highlight of the device, while things like faster charging, improved antennas and smoother haptics are welcome bonuses. More
importantly, this is Valve renewing its commitment to portable PC gaming, and that’s a relief to see. The Steam Deck is the granddaddy of handheld PCs and Valve
has the resources to continue innovating in this space. For now, the OLED model is a half-step toward the Steam Deck 2, which may be the final version of the
device — unless Valve finally learns how to count to three.
</item 164>

<item 165>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
Unlike the last-gen model, the 2022 iPad sports a larger 10.9-inch screen, USB-C support, and a faster processor. Read our review.

The best ebook reader deals

The 2019 Kindle Oasis with 8GB of storage and ads is available for $199.99 ($50 off) at Best Buy. The 7-inch e-reader sports physical page-turning buttons and a
waterproof 300ppi E Ink display but lacks the USB-C support found in newer Kindles. Read our review.

The best smart speaker deals

The best smart display deals

Echo Show 5 (third-gen) $ 50 $ 90 44 % off $ 50 $ 50 $ 90 44 % off The new Echo Show 5 is just as small as its predecessor but features updated mics and a
speaker system that delivers double the bass and clearer sound quality.
</item 165>

<item 166>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
A formidable alternative to the Elite

Connectivity: Xbox wireless, Bluetooth, wired / Connector type: USB-C / Mappable rear buttons: Four / Software customization: No / Power: AA batteries or add-on
rechargeable

The Scuf Instinct Pro finds itself in a bit of a weird spot, as it’s the only wireless option from a third party, but it’s by far the most expensive Xbox
controller around (it starts at $199.99). The one I tested clocked in at $263.91 with a special faceplate and added color accents. That’s more than the Xbox
Series S occasionally sells for, which is an entire console. Still, you’re in for a treat if you’re okay with spending that kind of money, as the Instinct Pro
is arguably better than Microsoft’s Elite in some very specific ways — primarily, its comfort and implementation of rear buttons and hair triggers.

Scuf’s Instinct Pro is ultra-premium and very customizable — for an added cost. The magnetic faceplate and sticks are easy to pop off and swap out.
</item 166>

<item 167>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It also packs an M2 chip (the same one powering the MacBook Air and Mac Mini) and an exclusive Hover Mode for the second-gen Apple that allows you to see a
preview of what your stylus will do when you hover over the screen.

iPad Mini Photograph: Apple

The iPad Mini (8/10, WIRED Recommends) is our go-to tablet for travel. It's small enough to slip into my backpack and fits perfectly on an airplane tray table.
With an 8.3-inch display, it's great for watching movies or reading ebooks, as well as sketching and taking notes with the second-generation Apple Pencil.
Equipped with an A15 Bionic processor (the same chip powering the 2021 iPhone 13), it can handle taxing apps and games with ease. It should have enough power to
last you for many years. It's worth noting Apple is rumored to be launching a next-gen version soon, but this is still a solid tablet if you don't need the
latest and greatest.
</item 167>

<item 168>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
It makes a great PC controller, too.

But while the de facto Xbox gamepad strikes the right balance of quality, comfort, versatility, and price, there are several alternatives worth cross-shopping
if you have specific needs — ranging from high-end options like the Xbox Elite Series 2 and Scuf Instinct Pro to quality budget picks like the PowerA Enhanced
Wired Controller.

What we’re looking for Connectivity Is it wireless? Does it support Bluetooth? Or is it wired only? If so, is the cable replaceable? Quality Does it feel cheap
or nicely made? Any glitches or reliability issues while testing? Extra features Does it have handy extras like remappable buttons, or extra ones? Customization
Can you remap buttons or tune it with custom software profiles? Are there fun cosmetic flares to its design? Value Is it priced affordably, about average, or
does it come at a steep premium?
</item 168>

<item 169>
The best Xbox controller to buy right now (The Verge, 2023-11-21T20:04:33+00:00)
You can get all of those in a $59.99 accessories pack, which turns the Elite Series 2 Core back into a standard Elite Series 2, but that sets you back $10 more
than just going for the Elite Series 2 to start with.

You must also be aware that the Elite has a bit of a reputation for lackluster quality control, with horror stories from users about going through multiple
replacements under warranty. Microsoft extended the controller’s warranty from 90 days to a year in late 2020 to help address concerns, but buying an Elite
Series 2 may still feel like a slightly risky proposition. However, when you nail that perfect sequence — switching to your pistol and landing a headshot with a
quick pop-pop of the hair trigger while your thumbs stay firmly planted on the sticks — it can feel worth it.
</item 169>

<item 170>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$893 at Amazon

Sony InZone H3 $ 58 $ 100 42 % off $ 58 $ 58 $ 100 42 % off The InZone H3 is the wired (3.5mm / USB-A) model in Sony’s latest lineup of gaming headsets, which
are compatible with both PlayStation and PC. You can customize the audio profile of InZone headsets with the InZone companion app and Sony’s Spatial Sound
Personalizer. $58 at Amazon$60 at Best Buy

Elgato Stream Deck Mini $ 59 $ 80 26 % off $ 59 $ 59 $ 80 26 % off Elgato’s Stream Deck Mini is a smaller, six-key version of its popular macro pads. Its LCD
keys can be customized to offer quick one-button macros during a livestream, or it can simply control shortcuts on your computer and connect to your smart home.
</item 170>

<item 171>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
However, it starts with just 8GB of RAM and lacks the third USB-C / Thunderbolt port found on the M3 Pro and M3 Max models (as well as Thunderbolt 4 speeds).

The M3 MacBook Pro may be a bit of an odd middle child in some ways, but it’s still a very good laptop — especially if you can get it on a deal that puts more
price distance between it and the M3 Pro version. We’ve already seen the base model with 512GB of storage on sale for $150 off during Black Friday and Cyber
Monday, and right now, it’s actually available for an even better $1,399 ($200 off) at Amazon, Best Buy, and B&H Photo. The 1TB configuration is also selling
for its all-time low of $1,599 ($200 off) at Best Buy and B&H Photo, while the configuration with base storage and 16GB of RAM is selling for $1,599 ($200 off)
at B&H Photo.
</item 171>

<item 172>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
If it's within your budget, we recommend the model with 16GB of RAM, which is $150 off at B&H photo. And if you upgrade to a model with the M3 Pro chip for an
even speedier experience — you'll get a $200 discount as it's down to $2,199 at B&H Photo. We gave the new M3 MacBook Pros an appreciative review and named them
the best option for creatives in our buyer’s guide.

Read our review of the new MacBook Pros with the M3 chip

MacBook Air (15-inch, 2023, M2)

The 15-inch MacBook Air arrived in June and added a little more screen real estate to an already great machine. It’s down to $1,049 for Black Friday at Amazon
and Best Buy. That’s the same as the all-time low it’s hit a few times these past couple of months. It's $200 off at B&H Photo.
</item 172>

<item 173>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It's compatible with accessories like the first-generation Apple Pencil and Apple's Smart Keyboard.

This iPad (7/10, WIRED Review) isn't our top choice (we recommend the ninth-gen model over this one largely due to the price). But it does pack a few notable
changes. With no Home button and slimmer bezels around the screen, it has a modern design. There's an upgraded rear camera and the selfie camera has moved to
the center of the iPad for video calls. Under the hood is Apple's A14 Bionic chip (the same that's in the iPhone 12), so it's more powerful than the last-gen
model. It was on sale for the same price last Cyber Monday.

iPad Air Photograph: Apple

If you're looking for an iPad that's a bit more powerful than the ninth-gen model, we recommend the iPad Air (8/10, WIRED Recommends).
</item 173>

<item 174>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Whenever you come back to your workstation with your MacBook, all you have to do is plug it in and you instantly have a multi-monitor setup. With an output of
up to 60 watts, you can use the dock to charge your laptop too.

Claiming the top spot in our Best USB Flash Drives guide, the SanDisk Extreme Pro balances speed, reliability, and price. The sleek aluminum case has a loop for
attaching it to a keyring and a slider to push out the USB-A plug. It is fast, performs reliably (we've been using one regularly for two years), and comes with
a lifetime warranty.

Best Prime Day Tablet Deals

Photograph: OnePlus

The OnePlus Pad (8/10, WIRED Recommends) is one of the few Android tablets we think is a worthy iPad alternative. It offers good performance, has great battery
life, and an excellent 144-Hz, 11.6-inch LCD display.
</item 174>

<item 175>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Mac Mini M2

The base model of Apple diminutive desktop computer, the Mac mini, is currently on sale for $100 off for Black Friday at Amazon, B&H Photo, Best Buy. It earned
an 86 in our review because it packs a lot of processing power, using the same M2 chip as the two current-model MacBook Airs — but it’s much cheaper than either
laptop. If you need a little more storage, you can get it with 512GB of SSD for $699 at B&H Photo.

Your Black Friday Shopping Guide: See all of Yahoo’s Black Friday coverage, here. Follow Engadget for Black Friday tech deals. Learn about Black Friday trends
on In The Know. Hear from Autoblog’s experts on the best Black Friday deals for your car, garage, and home, and find Black Friday sales to shop on AOL,
handpicked just for you.
</item 175>

<item 176>
What we expect at Apple's Scary Fast event: M3-powered MacBook Pros and new iMacs (Engadget, 2023-10-26T19:15:49+00:00)
Unless demand drops, Kuo said supply may remain tight until early 2024.

MacBook sales have waned this year, mainly due to "the limited M2 computing power upgrade," Kuo wrote on X. That might be a reason why Apple is willing to start
shipping M3 MacBook Pros now, even if supply is constrained. Announcing new models just a few days before reporting quarterly earnings could help give investors
confidence in the company (recent increases of Apple TV+, Apple Arcade and Apple News+ prices could play into that too).

If M3-powered models don't lead to a boost in sales, though, Kuo suggests it's more likely that a MacBook Pro with a new design will arrive in 2025.
Furthermore, Apple may try to beef up the division with a more budget-friendly MacBook that has an annual sales target of between 8 million and 10 million.

USB-C accessories

Rumors also point to Apple unveiling more USB-C accessories as it shifts away from the Lightning port.
</item 176>

<item 177>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
We recommend Satechi's 108-watt wall charger if you own a MacBook Pro. It comes with three USB-C ports, each with the ability to charge at 100 watts if only one
device is connected (making it perfect for the 16-inch MacBook Pro). But if you want to charge three gadgets simultaneously, it'll charge them at 45, 30, and 30
watts, respectively, 58, 30, and 20 watts, or 65, 20, and 20 watts, depending on what you're charging. It's also on the larger side, but it's not as big as the
one from Apple, and the plug folds up too.

Satechi 165-Watt GaN Four-Port Charger Photograph: Satechi

This handy charger has enough power to juice up two MacBook Pro models simultaneously. But it's also great if you have a lot of devices around your desk that
constantly need to be charged.
</item 177>

<item 178>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
It's $200 off at B&H Photo. We gave it a 96 in our review and liked how the bigger screen let you get the most out of the M2 processor.

Now that the M3 MacBook Pros have arrived, we’re guessing Apple will come out with M3-enabled Air models in 2024. Still the M2 has plenty of processing power
and will serve you well as both a casual machine for playing games and watching shows, but can also hold its own with productivity tasks.

MacBook Air (13-inch, 2022, M2)

The M2-powered, 13-inch MacBook Air is on sale for $929 at B&H Photo. It’s our top recommendation for a MacBook and beat out all brands in our laptop guide. The
M2 chip is impressively fast and capable, the design is solid and the display is lovely. It’s more than capable for both work and play and should give you years
of dependable use.
</item 178>

<item 179>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Plus, when paired with Apple’s Vision Pro headset, they support lossless audio.

During Black Friday, we saw steep discounts on both versions of the latest AirPods Pro, with retailers taking up to $60 off. However, these deals have since
disappeared, and you can only buy the AirPods Pro without USB-C for $189.99 in-store from the Micro Center. The second best discount is available at B&H Photo,
where anybody can order the 2022 buds without USB-C for $229 ($20 off). The buds with USB-C support, meanwhile, are only $3 off at $237 from Amazon, Walmart,
and B&H Photo— though Best Buy’s Plus and Total members can save $12.50.

AirPods (second-gen) deals

Alternatively, you can buy a pair of the second-gen AirPods with a wired charging case.
</item 179>

<item 180>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
Many of the features won't work with an Android phone, but the core features will.

The Beats Studio Pro Wireless Headphones (7/10, WIRED Review) pack excellent noise canceling, good sound quality, and great wireless range. They also offer a
stable fit and compact design. They are missing a few key features though, including multi-band EQ and sensors for auto-pause. But improved sound quality and
active noise canceling, as well as a few neat features for both Apple and Android devices, make these a good option—especially on sale. They're $10 cheaper than
they were on Prime Day, making this the lowest price we've tracked.

The Beats Fit Pro (9/10, WIRED Recommends) deliver great sound and a comfortable fit. With Apple's proprietary H1 chip, they work like AirPods when used with an
iPhone. But they also work great with Android, complete with an app that allows you to customize the controls and perform a fit test.
</item 180>

<item 181>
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
</item 181>

<item 182>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Yes. But you might find that the screen and the battery justify the double dip. For someone like me, who puts hundreds of hours into the Steam Deck each year,
the upgrade is inescapable.

And if you don’t have a Steam Deck? How many times can I say it: This is my favorite console ever. And it just got better.

The Steam Deck OLED will be available Nov. 16 to purchase through the Steam storefront. The hardware was reviewed with a unit provided by Valve. Vox Media has
affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via affiliate links. You can find
additional information about Polygon’s ethics policy here .
</item 182>

<item 183>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It does have the same M2 chip as the 13-inch MacBook Air (our top pick in our Best MacBooks guide), but it still comes with the same 13.3-inch display, 720p
webcam, and two Thunderbolt USB-C ports. Performance is great, and there's reliable battery life, but we don't suggest it for processor-intensive workloads.

MacBook Air Photograph: Apple

The 15-inch MacBook Air (8/10, WIRED Recommends) is the first large-screen option within the Air family. It packs all the same features as the 13-inch MacBook
Air including a redesigned chassis, 1080p webcam, and M2 chip—while still maintaining a lightweight and thin design. It's an excellent option for those who
spend all day working off a laptop and don't want to plug into an external monitor.

This is our favorite external keyboard in our guide to Best MacBook Accessories. It's a great option if you're a fan of the Magic Keyboard and are looking to
fully replicate your MacBook setup.
</item 183>

<item 184>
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
</item 184>

<item 185>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
These have dipped as low as $159 in the past, but this is still a good discount.

AirPods Pro Photograph: Apple

Apple just launched these AirPods (9/10, WIRED Recommends) back in September, and they're already on sale. They're identical to the old pair on the outside but
pack some internal upgrades. In addition to slightly improved sound, there's also a new Conversation Awareness mode (that turns the music down and boosts
Transparency mode so you can hear someone talking to you).

Jump to a Topic: iPads, MacBooks, Apple Watches, Beats and AirPods, Chargers, Cases and Accessories.

Apple Charger Deals

For more options, check out our Best Apple 3-in-1 Wireless Chargers and Best MagSafe Power Banks guides.

Anker MagGo 637 Photograph: Anker

Simply stick your iPhone to this cute little orb and it'll start charging.
</item 185>

<item 186>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
One of the company's 67W USB-C chargers is 37 percent off, bringing it to $38 and matching its all-time low. Our top 65W fast wall charger, Anker's 735
GaNPrime, is down to a new low price after a 38 percent discount. And the Anker Nano Power Bank is seeing one of its first discounts since coming on the market
a couple months ago.

Meta Quest 2 VR headset

The Meta Quest 2 VR headset is $50 off and down to $249 at several retailers. That matches the best price we’ve seen. At GameStop and Target, you can get the
device with a $50 gift card. Despite the launch of the impressive Quest 3, we still consider the Quest 2 to be one of the best VR headsets available right now —
precisely because of its more affordable price.
</item 186>

<item 187>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
If Microsoft lowers the price of the Xbox Series X, Microsoft could refund you the difference. Photo by Vjeran Pavic / The Verge

Now through January 31st, Microsoft will refund you the difference if it drops the price of a physical product purchased online from the Microsoft Store. The
same policy also applies if you find the product on sale at a lower price at a qualifying retailer, such as Amazon or Best Buy.

You can contact Microsoft’s Sales and Support team at 1-877-696-7786 to get a refund. If you purchase an item from a Microsoft Experience Center, you’ll have to
go back to that location with your receipt.

Newegg offers price matching on select items; these products are identified by the label “Price Match Guarantee” that appears in the price box on the right side
of the product page. This applies whether you find that lower price on Newegg or at what Newegg judges to be a major retailer.
</item 187>

<item 188>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
It clicks right into the bottom of your device, and even comes in fun colors. This model has a 12-watt Lightning connector but there is a 22.5-watt USB-C
version for the iPhone 15 or Android phones for $22 ($10 off). Both connectors fold away when you aren't using them. If you use a particularly thick case, this
may not work. You'll likely be able to charge most phones fully once before needing to recharge the power bank itself via the included USB-C cable.

We are big fans of the Backbone One (8/10, WIRED recommends) and it appears in our Best Mobile Game Controllers guide. It slides open to cradle your phone and
is very responsive, with buttons and bumpers that feel nice and clicky. The USB-C version that is on sale will work with most Android phones and the new iPhone
15 range.

This 2-in-1 charger is featured in our guide to the Best MagSafe Accessories. The price matches the lowest we have tracked.
</item 188>

<item 189>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Around that, you’ll see a series of small screws that signal the company’s newfound push into repairability spurred on by the broader call for right to repair
legislation. There is also a heat vent on either side.

The Pros are a good bit thicker than the Air. The 14- and 16-inch are 0.61 and 0.66 inches tall, respectively, versus the 15-inch Air’s 0.45 inches. This is
due, in no small part to the Pros’ inclusion of a fan and airflow system. You’re unlikely to trigger the fan during most everyday operations, but more complex
tasks like 3D rendering require a lot of compute power, so it’s there when you need it. Meanwhile, the 14-inch Pro (3.4 pounds) weighs just a hair more than the
15-inch Air (3.3 pounds). At 4.7/4.8 pounds (for the M3 Pro and Max), there’s a pronounced increase with the 16-inch Pro.
</item 189>

<item 190>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We strongly recommend OnePlus’ magnetic keyboard, which is also on sale for $100 ($50 off), however, if you purchase directly from the company's website, you
can get the keyboard bundled for free.

The 9th-gen iPad (8/10, WIRED Recommends) is our favorite iPad for most people, even though it's one generation behind. Aside from costing less than the current
10th-gen model, it is still compatible with the same accessories as the first-gen Apple Pencil. It retains the physical Home button with Touch ID at the bottom
of the screen.

Pixel Tablet Photograph: Google

Google's Pixel Tablet (7/10, WIRED Recommends) is part tablet, part smart display. It comes with a charging dock that doubles as a speaker, so you can pump out
the tunes and get answers from Google Assistant at a moment's notice. Take it off the charger and you get a full Android tablet experience.
</item 190>

<item 191>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
It’s simple math. People can’t get enough of the things. The Pro has three Thunderbolt 4/USB-C ports to the Air’s two. Also, for some reason, all of the ports
(save for the headphone jack) are all on the same side with the Air. Things can get crowded fast. Both systems have the latest MagSafe connector — though I’d
like to point out that despite being a bespoke charger, you’re able to top the laptops up faster via Thunderbolt. The other important addition on the Pro side
is an HDMI port, which is key for the aforementioned external display support.

From an industrial design perspective, not much has changed here from the 2021 model. Apple settled into a look it likes, balancing rounded edges with a flat,
almost boxy design that isn’t dissimilar from the iPhone in that respect. On top is the familiar reflective Apple logo, while “MacBook Pro” is etched into the
bottom.
</item 191>

<item 192>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
On the outside, the Go 3 is definitely giving MacBook Air — the main difference being that the Go 3's screen is a touchscreen.

More laptop deals

Traditional laptops

2-in-1 laptops

Chromebooks

Gaming laptops

Headphone and earbud deals

Why we like it

Narrowing down a headphones upgrade from so many on-sale options is less overwhelming when you've confirmed that you want to stick with a super premium, super
reputable brand like Bose — but also that you want to stick to a budget. There's only one pair of Bose over-ear headphones you can grab for just under $200, and
that's the QuietComfort 45s at a record-low price of $199. This classic pair secures top-of-the-line ANC, 20 hours of battery life, and all-day comfort for less
than half of the AirPods Max's sale price.
</item 192>

<item 193>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 193>

<item 194>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We think it's probably due for an update soon though.

Photograph: Amazon

If you like to take digital notes, the Kindle Scribe (8/10, WIRED Recommends) is the first of Amazon's e-readers that lets you write on the enormous 10.2-inch
screen like a regular notebook. However, if you want to write in the margins of books, you'll have to settle for using sticky notes. That's frustrating given
the point of spending this kind of money is to write on it (marking up books is better on the Kobo Elipsa).

Photograph: Amazon

The Fire Max 11 (5/10, WIRED Review) is Amazon's biggest, nicest, and most overpriced Fire tablet. This deal makes it much more palatable. The display and new
fingerprint sensor are nice, as is the ability to use the keyboard without resorting to Bluetooth, but the Fire OS operating system leaves much to be desired
(like a decent app store).
</item 194>

<item 195>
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
</item 195>

<item 196>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Lenovo also offers a price guarantee refund for laptops and personal desktop computers bought from Lenovo.com within 30 days of purchase. To receive a refund,
you must contact Customer Care and show the lower price of the identical product offered on Lenovo.com. This policy doesn’t apply to doorbuster or clearance
products, however.

Lowe’s will match the price of identical, in-stock products when you present an ad, product listing, or photo from a qualifying online or local retailer,
including Amazon, Best Buy, Target, and Walmart. The product must be purchased directly from the retailer and not a third-party seller, however, and it doesn’t
apply to special sales like Black Friday and other various holiday promotions. Lowe’s also doesn’t match prices from one Lowe’s store to another. To request a
price match, head to the store, call 1-877-465-6937, or chat online.

If Microsoft lowers the price of the Xbox Series X, Microsoft could refund you the difference.
</item 196>

<item 197>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
Discounts on Apple products are few and far between. Luckily, with Amazon's second big sale event of the year (officially called Prime Big Deal Days), we've
found a variety of Prime Day Apple deals. That includes iPads, Apple Watches, iPhone cases, and MagSafe accessories. These deals aren't just at Amazon
either—we've linked to other retailers like Best Buy when available.

WIRED Featured Deals

Updated October 11: We added new deals on the Apple Magic Keyboard, Apple Studio Display, ESR HaloLock 3-in-1 Travel Wireless Charging Set, Monoprice Extra Wide
Microfiber Desk Mat, and Apple AirTags.

Table of Contents

We test products year-round and independently recommend the best. If you buy something using links in our stories, we may earn a commission. This helps support
our journalism. Learn more.

iPad Deals

If you'd like more info, check out our Best iPads guide for an overview of every iPad model.
</item 197>

<item 198>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
Looking for a new Apple device? There's no time better than now. Whether you're on the hunt for a new iPad, MacBook, Apple Watch, or just a new iPhone case,
there are more Apple products on sale for Cyber Monday than you'll typically find at any other time of year. Here are some of our favorites. For more gadgets on
sale, be sure to check out our Best Cyber Monday Deals roundup.

We test products year-round and handpicked these deals. The discounts we show are based on actual street prices at retailers in the past few months. Products
that are sold out or no longer discounted as of publishing will be crossed out. We'll update this guide periodically.

Updated November 27: We've added a new deal on a 14-inch MacBook Pro (M3 Pro, 2023) and updated pricing and live deals as Cyber Monday comes to an end.

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.
</item 198>

<item 199>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
MacBook and Accessory Deals

Read our Best MacBooks guide for more info and other options.

Apple MacBook Air Photograph: Apple

The M1-powered MacBook Air (9/10, WIRED Recommends) is our favorite budget MacBook. It's a few years old by now, but it's still one of the most powerful laptops
you can buy for this price. It's fast and light and can make quick work of simple office tasks. It also has an improved keyboard (the one that doesn't break).
The Air can handle some light video editing if the need arises, but if you need more power, spring for one of the newer, beefier options.

MacBook Pro Photograph: Apple

We really only recommend this MacBook Pro (7/10, WIRED Review) if you want the touch bar.
</item 199>

<item 200>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Samsung Galaxy Watch 6

The new Samsung Galaxy Watch 6 is down to $270 for October Prime Day, which is the lowest price we've seen since it came out a few months ago. You can't get a
better smartwatch than this one if you have an Android phone (bonus points if you have a Samsung phone), and it's smaller and lighter than previous versions.
Samsung brought back the spinning bezel on the Classic version, which is which makes the software's UI easier to navigate, plus it has improved performance and
updated health and fitness tracking tools.

Apple iPad mini

The Apple iPad mini has dropped to $400 for October Prime Day. It's the best small tablet on the market right now and really your only option if you want a true
one-hand-friendly iPad. It's powered by Apple's A15 Bionic chip and sports a Touch ID-toting power button, solid cameras, a good battery life and a USB-C port
for charging.
</item 200>
=== END ITEM id=d0d628588a39afb2 ===
