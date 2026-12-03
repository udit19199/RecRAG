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

=== ITEM id=d32f3a742d310d25 ===
Gold sentences and facts:
Sentence 0: The third generation began including a 30-pin dock connector, allowing for FireWire or USB connectivity. This provided better compatibility with non-Apple machines, as most of them did not have FireWire ports at the time. Eventually Apple began shipping iPods with USB cables instead of FireWire, although the latter was available separately. As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer (while still allowing for use of FireWire to charge the device) in an attempt to reduce cost and form factor. As of the second-generation iPod Touch and the fourth-generation iPod Nano, FireWire charging ability has been removed. The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack phone connector which acts as both a headphone jack and a data port for the dock.
  Fact 0.0: The third generation of the iPod began including a 30-pin dock connector.
  Fact 0.1: The 30-pin dock connector allowed for FireWire or USB connectivity.
  Fact 0.2: The 30-pin dock connector provided better compatibility with non-Apple machines.
  Fact 0.3: Most non-Apple machines did not have FireWire ports at the time.
  Fact 0.4: Eventually Apple began shipping iPods with USB cables instead of FireWire.
  Fact 0.5: FireWire cables were still available separately for iPods.
  Fact 0.6: As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer.
  Fact 0.7: As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple still allowed FireWire to charge the device.
  Fact 0.8: Apple discontinued FireWire data transfer on those models in an attempt to reduce cost and form factor.
  Fact 0.9: As of the second-generation iPod Touch and the fourth-generation iPod Nano, FireWire charging ability has been removed.
  Fact 0.10: The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack phone connector.
  Fact 0.11: On the second-, third-, and fourth-generation iPod Shuffle, the single 3.5 mm minijack acts as both a headphone jack and a data port for the dock.
Sentence 1: The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed". Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12 Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
  Fact 1.0: The original USB 1.0 specification was introduced in January 1996.
  Fact 1.1: The original USB 1.0 specification defined data transfer rates of 1.5 Mbit/s 'Low Speed'.
  Fact 1.2: The original USB 1.0 specification defined data transfer rates of 12 Mbit/s 'Full Speed'.
  Fact 1.3: Microsoft Windows 95, OSR 2.1 provided OEM support for USB devices.
  Fact 1.4: The first widely used version of USB was 1.1.
  Fact 1.5: USB 1.1 was released in September 1998.
  Fact 1.6: The 12 Mbit/s data rate was intended for higher-speed devices such as disk drives.
  Fact 1.7: The 1.5 Mbit/s data rate was intended for low data rate devices such as joysticks.
  Fact 1.8: Apple Inc.'s iMac was the first mainstream product with USB.
  Fact 1.9: The iMac's success popularized USB itself.
  Fact 1.10: Apple removed all legacy ports from the iMac.
  Fact 1.11: Following Apple's removal of all legacy ports from the iMac, many PC manufacturers began building legacy-free PCs.
  Fact 1.12: The move to legacy-free PCs led to the broader PC market using USB as a standard.

Retrieved items:
<item 1>
USB
The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed".
Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12
Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple
Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy
ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
</item 1>

<item 2>
IOS version history
Current versions Version Build Processor support Application support Kernel Release date Device end - of - life iPad iPhone iPod Touch 3.1. 3 7E18 32 - bit ARM
Feb 2, 2010 N / A 1st gen 4.2. 1 8C148 Nov 22, 2010 3G 5.1. 1 9B206 May 7, 2012 1st gen N / A 6.1. 6 10B500 Feb 21, 2014 N / A 3GS 7.1. 2 11D257 32 / 64 - bit
ARM Jun 30, 2014 N / A 9.3. 5 13G36 Aug 25, 2016 2, 3, Mini 1 4S 5 10.3. 3 14G60 Jul 19, 2017 5, 5C N / A 11.4.
</item 2>

<item 3>
IPod
Apple introduced a new 8-pin dock connector, named Lightning, on September 12, 2012 with their announcement of the iPhone 5, the fifth generation iPod Touch,
and the seventh generation iPod Nano, which all feature it. The new connector replaces the older 30-pin dock connector used by older iPods, iPhones, and iPads.
Apple Lightning cables have pins on both sides of the plug so it can be inserted with either side facing up.
</item 3>

<item 4>
IPod
BMW released the first iPod automobile interface, allowing drivers of newer BMW vehicles to control an iPod using either the built-in steering wheel controls or
the radio head-unit buttons. Apple announced in 2005 that similar systems would be available for other vehicle brands, including Mercedes-Benz, Volvo, Nissan,
Toyota, Alfa Romeo, Ferrari, Acura, Audi, Honda, Renault, Infiniti and Volkswagen. Scion offers standard iPod connectivity on all their cars.
</item 4>

<item 5>
IPod
The third-generation iPod had a weak bass response, as shown in audio tests. The combination of the undersized DC-blocking capacitors and the typical
low-impedance of most consumer headphones form a high-pass filter, which attenuates the low-frequency bass output. Similar capacitors were used in the
fourth-generation iPods. The problem is reduced when using high-impedance headphones and is completely masked when driving high-impedance (line level) loads,
such as an external headphone amplifier. The first-generation iPod Shuffle uses a dual-transistor output stage, rather than a single capacitor-coupled output,
and does not exhibit reduced bass response for any load.
</item 5>

<item 6>
IPod Nano
The iPod Nano (stylized and marketed as iPod nano) is a portable media player designed and marketed by Apple Inc. The first generation model was introduced on
September 7, 2005, as a replacement for the iPod Mini, using flash memory for storage. The iPod Nano went through several differing models, or generations,
since its introduction. Apple discontinued the iPod Nano on July 27, 2017, citing lack of consumer interest in the product resulting in poor sales.
</item 6>

<item 7>
IPod
The third generation began including a 30-pin dock connector, allowing for FireWire or USB connectivity. This provided better compatibility with non-Apple
machines, as most of them did not have FireWire ports at the time. Eventually Apple began shipping iPods with USB cables instead of FireWire, although the
latter was available separately. As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer
(while still allowing for use of FireWire to charge the device) in an attempt to reduce cost and form factor. As of the second-generation iPod Touch and the
fourth-generation iPod Nano, FireWire charging ability has been removed. The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack
phone connector which acts as both a headphone jack and a data port for the dock.
</item 7>

<item 8>
IPod
Apple did not develop the iPod software entirely in-house, instead using PortalPlayer's reference platform based on two ARM cores. The platform had rudimentary
software running on a commercial microkernel embedded operating system. PortalPlayer had previously been working on an IBM-branded MP3 player with Bluetooth
headphones. Apple contracted another company, Pixo, to help design and implement the user interface under the direct supervision of Steve Jobs. As development
progressed, Apple continued to refine the software's look and feel. Starting with the iPod Mini, the Chicago font was replaced with Espy Sans. Later iPods
switched fonts again to Podium Sans—a font similar to Apple's corporate font, Myriad. iPods with color displays then adopted some Mac OS X themes like Aqua
progress bars, and brushed metal meant to evoke a combination lock. In 2007, Apple modified the iPod interface again with the introduction of the
sixth-generation iPod Classic and third-generation iPod Nano by changing the font to Helvetica and, in most cases, splitting the screen in half by displaying
the menus on the left and album artwork, photos, or videos on the right (whichever was appropriate for the selected item).
</item 8>

<item 9>
IOS version history
Current versions Version Build Processor support Application support Kernel Release date Device end - of - life iPad iPhone iPod Touch 3.1. 3 7E18 32 - bit ARM
32 - bit ARM 32 - bit 000000002010 - 02 - 02 - 0000 Feb 2, 2010 N / A 1st gen 4.2. 1 8C148 000000002010 - 11 - 22 - 0000 Nov 22, 2010 N / A 3G 5.1. 1 9B206
000000002012 - 05 - 07 - 0000 May 7, 2012 1st gen N / A 6.1. 6 10B500 000000002014 - 02 - 21 - 0000 Feb 21, 2014 N / A 3GS 7.1.
</item 9>

<item 10>
IPod Nano
Apple updated the Nano again on September 5, 2007. It also is the most like the iPod Classic. The third - generation Nano featured a 2 - inch (51 mm) QVGA (320
x 240) screen and a shorter, wider, heavier design, with new colors. New features included browsing via Cover Flow, a new user interface, video playback, and
support for new iPod Games. Users had to repurchase games bought a month before the debut of the new iPod as they were not supported. The Nano was announced in
a 4 GB version coming in silver and an 8 GB version coming in silver, turquoise, mint green, black, and Product Red. The battery lasted for approx. 24 hours on
audio playback and approx. 5 hours on video playback. On January 22, 2008, Apple released a pink version of the 8 GB iPod Nano.
</item 10>
=== END ITEM id=d32f3a742d310d25 ===

=== ITEM id=bde52e1aba9a745a ===
Gold sentences and facts:
Sentence 0: The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
  Fact 0.0: The flooding of the Nile (Arabic: eid wafa al-nayl) has been an important natural cycle in Egypt since ancient times.
  Fact 0.1: The flooding of the Nile is celebrated by Egyptians as an annual holiday for two weeks starting August 15.
  Fact 0.2: The annual holiday celebrating the flooding of the Nile is known as Wafaa El-Nil.
  Fact 0.3: The flooding of the Nile is also celebrated in the Coptic Church by ceremonially throwing a martyr's relic into the river.
  Fact 0.4: The Coptic name for this ceremony is The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba al-shahīd).
  Fact 0.5: Ancient Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
Sentence 1: With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other major cities in the Nile Delta.
  Fact 1.0: Egypt has over 90 million inhabitants.
  Fact 1.1: Egypt is the most populous country in North Africa and the Arab World.
  Fact 1.2: Egypt is the third-most populous country in Africa, after Nigeria and Ethiopia.
  Fact 1.3: Egypt is the fifteenth-most populous country in the world.
  Fact 1.4: The great majority of Egypt's people live near the banks of the Nile River, in an area of about 40,000 square kilometres (15,000 sq mi).
  Fact 1.5: The only arable land in Egypt is found in the area near the banks of the Nile River.
  Fact 1.6: The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely inhabited.
  Fact 1.7: About half of Egypt's residents live in urban areas.
  Fact 1.8: Most urban residents of Egypt are spread across the densely populated centres of greater Cairo, Alexandria and other major cities in the Nile Delta.

Retrieved items:
<item 1>
Egypt
With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and
Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square
kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely
inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other
major cities in the Nile Delta.
</item 1>

<item 2>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 2>

<item 3>
Flooding of the Nile
The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is
celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by
ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient
Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
</item 3>

<item 4>
Imbaba Bridge
The Imbaba Bridge is a major railway bridge located in Cairo, Egypt across the Nile River. It is located about 935 kilometers downstream from Aswan Dam. Imbaba
Bridge is currently the only railway bridge across the Nile in Cairo. The current version of the bridge was built between 1912 and 1924 by the Belgian firm
Baume-Marpent.
</item 4>

<item 5>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 5>

<item 6>
1928 Thames flood
The 1928 Thames flood was a disastrous flood of the River Thames that affected much of riverside London on 7 January 1928, as well as places further downriver.
Fourteen people died and thousands were made homeless when flood waters poured over the top of the Thames Embankment and part of the Chelsea Embankment
collapsed. It was the last major flood to affect central London, and, along with the disastrous North Sea flood of 1953, helped lead to the implementation of
new flood-control measures that culminated in the construction of the Thames Barrier in the 1970s.
</item 6>

<item 7>
Egypt
Ethnic Egyptians are by far the largest ethnic group in the country, constituting 91% of the total population. Ethnic minorities include the Abazas, Turks,
Greeks, Bedouin Arab tribes living in the eastern deserts and the Sinai Peninsula, the Berber-speaking Siwis (Amazigh) of the Siwa Oasis, and the Nubian
communities clustered along the Nile. There are also tribal Beja communities concentrated in the south-eastern-most corner of the country, and a number of Dom
clans mostly in the Nile Delta and Faiyum who are progressively becoming assimilated as urbanisation increases.
</item 7>

<item 8>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 8>

<item 9>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 9>

<item 10>
Nile
The Nile (Arabic: النيل ‎) is a major north - flowing river in northeastern Africa, and is commonly regarded as the longest river in the world, though some
sources cite the Amazon River as the longest. The Nile, which is 6,853 km (4,258 miles) long, is an ``international ''river as its drainage basin covers eleven
countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and
Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.
</item 10>
=== END ITEM id=bde52e1aba9a745a ===
