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

This file has 4 items.

=== ITEM id=703bcac36a93ef76 ===
Gold sentences and facts:
Sentence 0: The Scion Fuse is a concept car created under one of Toyota's brands, Scion. The Fuse was built by Five Axis Models in Huntington Beach, CA with assistance from MillenWorks. It was first introduced at the 2006 New York International Auto Show. According to Scion, the Fuse is a 2-door coupe with 4 seats and swan doors for clearer ground clearance.
  Fact 0.0: The Scion Fuse is a concept car created under one of Toyota's brands, Scion.
  Fact 0.1: The Scion Fuse was built by Five Axis Models in Huntington Beach, CA.
  Fact 0.2: The Scion Fuse was built with assistance from MillenWorks.
  Fact 0.3: The Scion Fuse was first introduced at the 2006 New York International Auto Show.
  Fact 0.4: According to Scion, the Fuse is a 2-door coupe with 4 seats.
  Fact 0.5: According to Scion, the Fuse has swan doors for clearer ground clearance.
Sentence 1: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 1.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 1.1: Toyota introduced larger cars such as the Toyota Corona Mark II.
  Fact 1.2: Toyota introduced larger cars such as the Toyota Cressida.
  Fact 1.3: Nissan (then known as Datsun) introduced larger cars such as the Datsun 810.
  Fact 1.4: Toyota and Nissan introduced larger cars such as the Mazda 616.
  Fact 1.5: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 1.6: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 1.7: A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants.
  Fact 1.8: A decade after the 1973 oil crisis, Honda, Toyota and Nissan established their luxury divisions Acura, Lexus and Infiniti, respectively.
  Fact 1.9: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.
Sentence 2: A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales for the F - Sport variants starting in July of the same year.
  Fact 2.0: A facelift was designed through late 2010.
  Fact 2.1: The facelift was patented on 7 January 2011 under design registration number 001845801 - 0004.
  Fact 2.2: The facelift was unveiled at the March 2012 Geneva Motor Show.
  Fact 2.3: The facelift came with new wheels, interior colors, new head and tail lamps and new grilles.
  Fact 2.4: New LED running lights were introduced with the facelift.
  Fact 2.5: The F Sport was introduced, with a honeycomb grille, 8-speed automatic transmission, and a unique sporty interior.
  Fact 2.6: In the US, the new model uses the Lexus Enform telematics system.
  Fact 2.7: The Lexus Enform telematics system includes the Safety Connect SOS system and Shazam tagging.
  Fact 2.8: Sales began worldwide in April 2012 for the RX 350 and RX 450h.
  Fact 2.9: Sales of the F Sport variants started in July 2012.

Retrieved items:
<item 1>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 1>

<item 2>
Lexus RX
A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the
March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F
Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform
telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales
for the F - Sport variants starting in July of the same year.
</item 2>

<item 3>
Scion Fuse
The Scion Fuse is a concept car created under one of Toyota's brands, Scion. The Fuse was built by Five Axis Models in Huntington Beach, CA with assistance from
MillenWorks. It was first introduced at the 2006 New York International Auto Show. According to Scion, the Fuse is a 2-door coupe with 4 seats and swan doors
for clearer ground clearance.
</item 3>

<item 4>
Scion xD
The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing
the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion
showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
</item 4>

<item 5>
Scion (automobile)
Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion
brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed
trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their
vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the
United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into
Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
</item 5>

<item 6>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 6>

<item 7>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 7>

<item 8>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 8>

<item 9>
Scion bbX
The Scion bbX was first concept car to be revealed by Toyota for its daughter company, Scion. The concept was first shown at the New York International Auto
Show in 2003. As shown at the motor show, the bbX is very similar to the design of the Scion xB, sold for two generations from 2003 to 2015.
</item 9>

<item 10>
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 10>
=== END ITEM id=703bcac36a93ef76 ===

=== ITEM id=891d21e4a6136a36 ===
Gold sentences and facts:
Sentence 0: The climate in Southeast Asia is mainly tropical–hot and humid all year round with plentiful rainfall. Northern Vietnam and the Myanmar Himalayas are the only regions in Southeast Asia that feature a subtropical climate, which has a cold winter with snow. The majority of Southeast Asia has a wet and dry season caused by seasonal shift in winds or monsoon. The tropical rain belt causes additional rainfall during the monsoon season. The rain forest is the second largest on earth (with the Amazon being the largest). An exception to this type of climate and vegetation is the mountain areas in the northern region, where high altitudes lead to milder temperatures and drier landscape. Other parts fall out of this climate because they are desert like.
  Fact 0.0: The climate in Southeast Asia is mainly tropical-hot and humid all year round.
  Fact 0.1: The climate in Southeast Asia has plentiful rainfall.
  Fact 0.2: Northern Vietnam is one of the only regions in Southeast Asia with a subtropical climate.
  Fact 0.3: The Myanmar Himalayas is one of the only regions in Southeast Asia with a subtropical climate.
  Fact 0.4: The subtropical climate has a cold winter with snow.
  Fact 0.5: The majority of Southeast Asia has a wet and dry season caused by seasonal shift in winds or monsoon.
  Fact 0.6: The tropical rain belt causes additional rainfall during the monsoon season.
  Fact 0.7: The rain forest is the second largest on earth.
  Fact 0.8: The Amazon is the largest rain forest on earth.
  Fact 0.9: An exception to this type of climate and vegetation is the mountain areas in the northern region.
  Fact 0.10: In the northern mountain areas, high altitudes lead to milder temperatures and drier landscape.
  Fact 0.11: Other parts fall out of this climate because they are desert-like.
Sentence 1: Islam is the most widely practised religion in Southeast Asia, numbering approximately 240 million adherents which translate to about 40% of the entire population, with majorities in Indonesia, Brunei, Malaysia and in Southern Philippines with Indonesia as the largest and most populated Muslim country around the world. Countries in Southeast Asia practice many different religions. Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore. Ancestor worship and Confucianism are also widely practised in Vietnam and Singapore. Christianity is predominant in the Philippines, eastern Indonesia, East Malaysia and East Timor. The Philippines has the largest Roman Catholic population in Asia. East Timor is also predominantly Roman Catholic due to a history of Portuguese rule.
  Fact 1.0: Islam is the most widely practised religion in Southeast Asia.
  Fact 1.1: Islam has approximately 240 million adherents in Southeast Asia.
  Fact 1.2: Islam's adherents make up about 40% of the entire population of Southeast Asia.
  Fact 1.3: Islam is a majority religion in Indonesia, Brunei, Malaysia and Southern Philippines.
  Fact 1.4: Indonesia is the largest and most populated Muslim country in the world.
  Fact 1.5: Countries in Southeast Asia practice many different religions.
  Fact 1.6: Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore.
  Fact 1.7: Ancestor worship is widely practised in Vietnam and Singapore.
  Fact 1.8: Confucianism is widely practised in Vietnam and Singapore.
  Fact 1.9: Christianity is predominant in the Philippines, eastern Indonesia, East Malaysia and East Timor.
  Fact 1.10: The Philippines has the largest Roman Catholic population in Asia.
  Fact 1.11: East Timor is predominantly Roman Catholic due to a history of Portuguese rule.
Sentence 2: Islam arrived 1,400 years ago in Zhejiang. Today Islam is practiced by a small number of people including virtually all the Hui Chinese living in Zhejiang. Another religion present in the province is She shamanism (practiced by She ethnic minority).
  Fact 2.0: Islam arrived 1,400 years ago in Zhejiang.
  Fact 2.1: Islam is practiced today by a small number of people in Zhejiang.
  Fact 2.2: Islam is practiced by virtually all the Hui Chinese living in Zhejiang.
  Fact 2.3: Another religion present in Zhejiang is She shamanism.
  Fact 2.4: She shamanism is practiced by the She ethnic minority.

Retrieved items:
<item 1>
Amazon rainforest
Wet tropical forests are the most species-rich biome, and tropical forests in the Americas are consistently more species rich than the wet forests in Africa and
Asia. As the largest tract of tropical rainforest in the Americas, the Amazonian rainforests have unparalleled biodiversity. One in ten known species in the
world lives in the Amazon rainforest. This constitutes the largest collection of living plants and animal species in the world.
</item 1>

<item 2>
Southeast Asia
The climate in Southeast Asia is mainly tropical–hot and humid all year round with plentiful rainfall. Northern Vietnam and the Myanmar Himalayas are the only
regions in Southeast Asia that feature a subtropical climate, which has a cold winter with snow. The majority of Southeast Asia has a wet and dry season caused
by seasonal shift in winds or monsoon. The tropical rain belt causes additional rainfall during the monsoon season. The rain forest is the second largest on
earth (with the Amazon being the largest). An exception to this type of climate and vegetation is the mountain areas in the northern region, where high
altitudes lead to milder temperatures and drier landscape. Other parts fall out of this climate because they are desert like.
</item 2>

<item 3>
Zhejiang
Catholicism arrived 400 years ago in the province and Protestantism 150 years ago. Zhejiang is one of the provinces of China with the largest concentrations of
Protestants, especially notable in the city of Wenzhou. In 1999 Zhejiang's Protestant population comprised 2.8% of the provincial population, a small percentage
but higher than the national average.
</item 3>

<item 4>
Africa
Africans profess a wide variety of religious beliefs, and statistics on religious affiliation are difficult to come by since they are often a sensitive topic
for governments with mixed religious populations. According to the World Book Encyclopedia, Islam is the largest religion in Africa, followed by Christianity.
According to Encyclopædia Britannica, 45% of the population are Christians, 40% are Muslims, and 10% follow traditional religions. A small number of Africans
are Hindu, Buddhist, Confucianist, Baha'i, or Jewish. There is also a minority of people in Africa who are irreligious.
</item 4>

<item 5>
Zhejiang
Islam arrived 1,400 years ago in Zhejiang. Today Islam is practiced by a small number of people including virtually all the Hui Chinese living in Zhejiang.
Another religion present in the province is She shamanism (practiced by She ethnic minority).
</item 5>

<item 6>
Zhejiang
The predominant religions in Zhejiang are Chinese folk religions, Taoist traditions and Chinese Buddhism. According to surveys conducted in 2007 and 2009,
23.02% of the population believes and is involved in cults of ancestors, while 2.62% of the population identifies as Christian, decreasing from 3.92% in 2004.
The reports didn't give figures for other types of religion; 74.36% of the population may be either irreligious or involved in worship of nature deities,
Buddhism, Confucianism, Taoism, folk religious sects, and small minorities of Muslims.
</item 6>

<item 7>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 7>

<item 8>
Southeast Asia
Islam is the most widely practised religion in Southeast Asia, numbering approximately 240 million adherents which translate to about 40% of the entire
population, with majorities in Indonesia, Brunei, Malaysia and in Southern Philippines with Indonesia as the largest and most populated Muslim country around
the world. Countries in Southeast Asia practice many different religions. Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore.
Ancestor worship and Confucianism are also widely practised in Vietnam and Singapore. Christianity is predominant in the Philippines, eastern Indonesia, East
Malaysia and East Timor. The Philippines has the largest Roman Catholic population in Asia. East Timor is also predominantly Roman Catholic due to a history of
Portuguese rule.
</item 8>

<item 9>
Amazon rainforest
As indigenous territories continue to be destroyed by deforestation and ecocide, such as in the Peruvian Amazon indigenous peoples' rainforest communities
continue to disappear, while others, like the Urarina continue to struggle to fight for their cultural survival and the fate of their forested territories.
Meanwhile, the relationship between non-human primates in the subsistence and symbolism of indigenous lowland South American peoples has gained increased
attention, as have ethno-biology and community-based conservation efforts.
</item 9>

<item 10>
Sanjiang Church
Sanjiang Church (三江基督教堂) was a Christian church located in Yongjia County, near Wenzhou, in Zhejiang Province, China. The church was completed in December 2013.
The city of Wenzhou is a port city believed to have China's largest Christian community. Local Christians claim as many as 15 percent of the residents
Christians with the majority being Protestant. British missionary George Stott had set up churches in this area towards the end of the 19th century.
</item 10>
=== END ITEM id=891d21e4a6136a36 ===

=== ITEM id=2231eae47fc76fc1 ===
Gold sentences and facts:
Sentence 0: In winter, the Piedmont is colder than the coast, with temperatures usually averaging in the upper 40s–lower 50s °F (8–12 °C) during the day and often dropping below the freezing point at night. The region averages around 3–5 in (8–13 cm) of snowfall annually in the Charlotte area, and slightly more north toward the Virginia border. The Piedmont is especially notorious for sleet and freezing rain. Freezing rain can be heavy enough to snarl traffic and break down trees and power lines. Annual precipitation and humidity are lower in the Piedmont than in the mountains or the coast, but even at its lowest, the average is 40 in (1,020 mm) per year.
  Fact 0.0: In winter, the Piedmont is colder than the coast.
  Fact 0.1: In winter, Piedmont daytime temperatures usually average in the upper 40s to lower 50s °F (8–12 °C).
  Fact 0.2: In winter, Piedmont temperatures often drop below the freezing point at night.
  Fact 0.3: The region averages around 3–5 in (8–13 cm) of snowfall annually in the Charlotte area.
  Fact 0.4: The region averages slightly more snowfall annually north toward the Virginia border.
  Fact 0.5: The Piedmont is especially notorious for sleet and freezing rain.
  Fact 0.6: Freezing rain in the Piedmont can be heavy enough to snarl traffic and break down trees and power lines.
  Fact 0.7: Annual precipitation and humidity are lower in the Piedmont than in the mountains or the coast.
  Fact 0.8: Even at its lowest, the Piedmont's average annual precipitation is 40 in (1,020 mm) per year.
Sentence 1: WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX is owned and operated by Three Rivers Media Corporation.
  Fact 1.0: WXBX is an Oldies formatted broadcast radio station.
  Fact 1.1: WXBX broadcasts on 95.3 FM.
  Fact 1.2: WXBX is licensed to Rural Retreat, Virginia.
  Fact 1.3: WXBX serves the Wytheville and Wythe County, Virginia area.
  Fact 1.4: WXBX is owned and operated by Three Rivers Media Corporation.
Sentence 2: Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox River, and the Chickahominy River.
  Fact 2.0: Richmond is located at 37°32′N 77°28′W (37.533°N 77.467°W; 37.538, −77.462).
  Fact 2.1: According to the United States Census Bureau, Richmond has a total area of 62 square miles (160 km2).
  Fact 2.2: Of Richmond's total area, 60 square miles (160 km2) is land.
  Fact 2.3: Richmond has 2.7 square miles (7.0 km2), or 4.3%, of water.
  Fact 2.4: Richmond is located in the Piedmont region of Virginia.
  Fact 2.5: Richmond is at the highest navigable point of the James River.
  Fact 2.6: The Piedmont region is characterized by relatively low, rolling hills.
  Fact 2.7: The Piedmont region lies between the low, sea level Tidewater region and the Blue Ridge Mountains.
  Fact 2.8: Significant bodies of water in the Piedmont region include the James River, the Appomattox River, and the Chickahominy River.

Retrieved items:
<item 1>
North Carolina
In winter, the Piedmont is colder than the coast, with temperatures usually averaging in the upper 40s–lower 50s °F (8–12 °C) during the day and often dropping
below the freezing point at night. The region averages around 3–5 in (8–13 cm) of snowfall annually in the Charlotte area, and slightly more north toward the
Virginia border. The Piedmont is especially notorious for sleet and freezing rain. Freezing rain can be heavy enough to snarl traffic and break down trees and
power lines. Annual precipitation and humidity are lower in the Piedmont than in the mountains or the coast, but even at its lowest, the average is 40 in (1,020
mm) per year.
</item 1>

<item 2>
Victoria (Australia)
The Victorian Alps in the northeast are the coldest part of Victoria. The Alps are part of the Great Dividing Range mountain system extending east-west through
the centre of Victoria. Average temperatures are less than 9 °C (48 °F) in winter and below 0 °C (32 °F) in the highest parts of the ranges. The state's lowest
minimum temperature of −11.7 °C (10.9 °F) was recorded at Omeo on 13 June 1965, and again at Falls Creek on 3 July 1970. Temperature extremes for the state are
listed in the table below:
</item 2>

<item 3>
North Carolina
The Appalachian Mountains are the coolest area of the state, with temperatures averaging in the low 40s and upper 30s °F (6–3 °C) for highs in the winter and
falling into the low 20s °F (−5 °C) or lower on winter nights. Relatively cool summers have temperatures rarely rising above 80 °F (27 °C). Average snowfall in
many areas exceeds 30 in (76 cm) per year, and can be heavy at the higher elevations; for example, during the Blizzard of 1993 more than 60 in (152 cm) of snow
fell on Mount Mitchell over a period of three days. Mount Mitchell has received snow in every month of the year.
</item 3>

<item 4>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 4>

<item 5>
New York City
Winters are cold and damp, and prevailing wind patterns that blow offshore minimize the moderating effects of the Atlantic Ocean; yet the Atlantic and the
partial shielding from colder air by the Appalachians keep the city warmer in the winter than inland North American cities at similar or lesser latitudes such
as Pittsburgh, Cincinnati, and Indianapolis. The daily mean temperature in January, the area's coldest month, is 32.6 °F (0.3 °C); however, temperatures usually
drop to 10 °F (−12 °C) several times per winter, and reach 50 °F (10 °C) several days each winter month. Spring and autumn are unpredictable and can range from
chilly to warm, although they are usually mild with low humidity. Summers are typically warm to hot and humid, with a daily mean temperature of 76.5 °F (24.7
°C) in July and an average humidity level of 72%. Nighttime conditions are often exacerbated by the urban heat island phenomenon, while daytime temperatures
exceed 90 °F (32 °C) on average of 17 days each summer and in some years exceed 100 °F (38 °C).
</item 5>

<item 6>
Victoria (Australia)
The Mallee and upper Wimmera are Victoria's warmest regions with hot winds blowing from nearby semi-deserts. Average temperatures exceed 32 °C (90 °F) during
summer and 15 °C (59 °F) in winter. Except at cool mountain elevations, the inland monthly temperatures are 2–7 °C (4–13 °F) warmer than around Melbourne (see
chart). Victoria's highest maximum temperature since World War II, of 48.8 °C (119.8 °F) was recorded in Hopetoun on 7 February 2009, during the 2009
southeastern Australia heat wave.
</item 6>

<item 7>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 7>

<item 8>
Philadelphia
The January daily average is 33.0 °F (0.6 °C), though, in a normal winter, the temperature frequently rises to 50 °F (10 °C) during thaws and dips to 10 °F (−12
°C) for 2 or 3 nights. July averages 78.1 °F (25.6 °C), although heat waves accompanied by high humidity and heat indices are frequent; highs reach or exceed 90
°F (32 °C) on 27 days of the year. The average window for freezing temperatures is November 6 thru April 2, allowing a growing season of 217 days. Early fall
and late winter are generally dry; February's average of 2.64 inches (67 mm) makes it the area's driest month. The dewpoint in the summer averages between 59.1
°F (15 °C) to 64.5 °F (18 °C).
</item 8>

<item 9>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 9>

<item 10>
Richmond, Virginia
Richmond's original street grid, laid out in 1737, included the area between what are now Broad, 17th, and 25th Streets and the James River. Modern Downtown
Richmond is located slightly farther west, on the slopes of Shockoe Hill. Nearby neighborhoods include Shockoe Bottom, the historically significant and
low-lying area between Shockoe Hill and Church Hill, and Monroe Ward, which contains the Jefferson Hotel. Richmond's East End includes neighborhoods like
rapidly gentrifying Church Hill, home to St. John's Church, as well as poorer areas like Fulton, Union Hill, and Fairmont, and public housing projects like
Mosby Court, Whitcomb Court, Fairfield Court, and Creighton Court closer to Interstate 64.
</item 10>
=== END ITEM id=2231eae47fc76fc1 ===

=== ITEM id=176aa17a451ecbeb ===
Gold sentences and facts:
Sentence 0: Andrew Lang  (31 March 1844 – 20 July 1912 ) was a Scottish poet, novelist, literary critic, and contributor to the field of anthropology. He is best known as a collector of folk and fairy tales. The Andrew Lang lectures at the University of St Andrews are named after him.
  Fact 0.0: Andrew Lang was born on 31 March 1844.
  Fact 0.1: Andrew Lang died on 20 July 1912.
  Fact 0.2: Andrew Lang was a Scottish poet.
  Fact 0.3: Andrew Lang was a Scottish novelist.
  Fact 0.4: Andrew Lang was a Scottish literary critic.
  Fact 0.5: Andrew Lang was a contributor to the field of anthropology.
  Fact 0.6: Andrew Lang is best known as a collector of folk and fairy tales.
  Fact 0.7: The Andrew Lang lectures at the University of St Andrews are named after Andrew Lang.
Sentence 1: Prince Prigio is a literary and comic fairy tale written by Andrew Lang in 1889, and illustrated by Gordon Browne. It draws in Lang's folklorist background for many tropes.
  Fact 1.0: Prince Prigio is a literary and comic fairy tale.
  Fact 1.1: Prince Prigio was written by Andrew Lang in 1889.
  Fact 1.2: Prince Prigio was illustrated by Gordon Browne.
  Fact 1.3: Prince Prigio draws in Andrew Lang's folklorist background for many tropes.

Retrieved items:
<item 1>
Dmitry Borisovich
Dmitry Borisovich (; 11 September 1253, Rostov – 1294, Rostov) was a Russian nobleman. He was the eldest of the three sons of Prince Rostov Boris Vasylkovych
from his marriage to Princess Maria Yaroslavna of Murom. He was Prince of Rostov (1278–1286 and 1288–1294) and Prince of Uglich (1285–1288).
</item 1>

<item 2>
Liu Ju
Liu Ju (; 128–91 BC), formally known as Crown Prince Wei (衛太子) and posthumously as Crown Prince Li (戾太子, literally "the Unrepentant Crown Prince") was a Western
Han Dynasty crown prince. He was the eldest son and the heir apparent to his father, Emperor Wu of Han, until his death at age 38 during the political turmoil
in 91 BC. Contrary to his less-than-flattering posthumous name, Liu Ju was generally regarded by historians as a well-mannered, benevolent, morally upright man
who, by circumstances out of his control, was forced into an uprising against his father's army and died as a consequence of the rebellion.
</item 2>

<item 3>
Gino Bartali
Gino Bartali (; 18 July 1914 – 5 May 2000), nicknamed Gino the Pious and (in Italy) Ginettaccio, was a champion road cyclist. He was the most renowned Italian
cyclist before the Second World War, having won the Giro d'Italia twice, in 1936 and 1937, and the Tour de France in 1938. After the war he added one more
victory in each event: the Giro d'Italia in 1946 and the Tour de France in 1948. His second and last Tour de France victory in 1948 gave him the largest gap
between victories in the race.
</item 3>

<item 4>
Pōmare V
Pōmare V (3 November 1839 – 12 June 1891) was the last monarch of Tahiti, reigning from 1877 until his forced abdication in 1880. He was the son of Queen Pōmare
IV.
</item 4>

<item 5>
Xhelal Bey Zogu
Prince Xhelal Bey Zogu (14 May 1881 in Castle Burgajet, Ottoman Empire – 26 February 1944 in Turkey) was a son of Xhemal Pasha Zogu ( 1860–1911) and Melek Zogu
(1860–1884). As Xhemal's eldest son, Zogu was expected to be selected over his half-brother Zog of Albania to lead the family and to inherit his hereditary
responsibilities as Governor of Mati; however, for unknown reasons, he was passed over. Prince Xhelal's "Bey" title derives from the Turkish title applied to
leaders or rulers during the Ottoman Empire with variations including Beyg, Begum, Bygjymi.
</item 5>

<item 6>
Al Neri
Albert ``Al ''Neri is a fictional character appearing in Mario Puzo's novel The Godfather and Francis Ford Coppola's trilogy of films based on it. In all three
motion pictures, he is portrayed by actor Richard Bright. He functions as Michael Corleone's personal enforcer and assassin.
</item 6>

<item 7>
Princess Pei
Princess Pei (裴王后, personal name unknown) (died 354) was the wife of the Chinese state Former Liang's ruler Zhang Chonghua. Very little is known about her,
including when Zhang Chonghua made her his princess. After Zhang Chonghua's death in 353, Zhang Chonghua's brother Zhang Zuo served as regent, and in early 354,
he formally took over the role of ruler, with the approval of the mother of Zhang Chonghua, Princess Dowager Ma (who was said to have had an affair with him).
He then, for reasons unknown, executed Princess Pei.
</item 7>

<item 8>
Prince Prigio
Prince Prigio is a literary and comic fairy tale written by Andrew Lang in 1889, and illustrated by Gordon Browne. It draws in Lang's folklorist background for
many tropes.
</item 8>

<item 9>
Qin Zhong
Qin Zhong or Zhong of Qin (, died 822 BC) was the fourth ruler of the state of Qin (r. 844 to 822 BC) during China's Zhou dynasty. Qin at the time was a small
fief that had been granted to his great-grandfather Feizi for his work breeding horses for King Xiao of Zhou. Qin Zhong succeeded his father Gongbo, who died in
845 BC. Their ancestral name was Ying ().
</item 9>

<item 10>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 10>

<item 11>
Tiberius Coruncanius
Tiberius Coruncanius (died 241 BC) was a consul of the Roman Republic in 280 BC. As a military commander in that year and the following, he was known for the
battles against Pyrrhus of Epirus that led to the expression "Pyrrhic victory". He was the first plebeian Pontifex Maximus, and possibly the first teacher of
Roman law to offer public instruction.
</item 11>

<item 12>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 12>

<item 13>
Childebrand I
Childebrand I (678, Heristal - 751) was a Frankish duke ("dux"), son of Pepin of Heristal and Alpaida, brother of Charles Martel. He married Emma of Austrasia
and was given Burgundy by his father. He distinguished himself in the expulsion of the Saracens from France.
</item 13>

<item 14>
Fabio Mignanelli
Fabio Mignanelli was born in Siena ca. 1486, the son of Pietro Paolo Mignanelli and Onorata Saraceni. He attended the University of Siena, becoming a doctor of
both laws. He then became a professor of law at the University of Siena.
</item 14>

<item 15>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 15>

<item 16>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 16>

<item 17>
Emmanuel Louis Marie Guignard, vicomte de Saint-Priest
Emmanuel Louis Marie Guignard, vicomte de Saint-Priest (1789 – February 26, 1881), was a French politician and diplomat during the Bourbon Restoration. He was
the son of François-Emmanuel Guignard, comte de Saint-Priest, one of King Louis XVI of France's last ministers. Born during the opening days of the French
Revolution, he was the godson of Queen Marie Antoinette.
</item 17>

<item 18>
Nicholas II of Niemodlin
Nicholas II of Niemodlin (; – 27 June 1497), was a Duke of Opole-Brzeg-Strzelce-Niemodlin in 1476 (as co-ruler of his father) and sole Duke of Niemodlin from
1476 until his death.
</item 18>

<item 19>
Artaserse (Vinci)
Artaserse is an opera ("dramma per musica") in three acts composed by Leonardo Vinci to an Italian libretto by Metastasio. This was the first of many musical
settings of arguably Metastasio's most popular libretto, and Vinci and Metastasio were known to have collaborated closely for the world premiere of the opera in
Rome. This was the last opera Vinci composed before his death, and also considered to be his masterpiece, and is known among baroque opera enthusiasts for its
florid vocal lines and taxing tessituras. It premiered during the carnival season on 4 February 1730 at the Teatro delle Dame in Rome. As women were banned from
the opera stage in Rome in the 18th century, all the female roles in the original production were taken up by castrati. However, subsequent 18th-century
productions outside Rome included women in the cast.
</item 19>

<item 20>
Justin Tuveri
Justin Tuveri (May 13, 1898 – October 5, 2007) was, at age 109, one of the last Italian veterans of the First World War and a French citizen at the time of his
death.
</item 20>

<item 21>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 21>

<item 22>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 22>

<item 23>
Prospero Gallinari
Prospero Gallinari (1 January 1951 – 14 January 2013), also known as "Gallo" (i.e. "rooster"), was an Italian terrorist, a member of the Red Brigades (BR) in
the 1970s and 1980s.
</item 23>

<item 24>
A Prisoner of Birth
A Prisoner of Birth is a mystery novel by English author Jeffrey Archer, first published on 6 March 2008 by Macmillan. This book is a contemporary retelling of
Dumas's "The Count of Monte Cristo". The novel saw Archer return to the first place in the fiction best-seller list for the first time in a decade.
</item 24>

<item 25>
Annibale Bergonzoli
Annibale Bergonzoli (1 November 1884 – 31 July 1973), nicknamed ""barba elettrica"", "Electric Whiskers", was an Italian Lieutenant General who served during
World War I, the Spanish Civil War and World War II. In 1940 he commanded the defences of Bardia, Libya. In February 1941, after the disastrous Battle of Beda
Fomm, Bergonzoli surrendered to Australian forces. He was held as a prisoner in India and the USA before being repatriated to Italy. Bergonzoli settled in his
birthplace, Cannobio, and died there in 1973.
</item 25>

<item 26>
Prince Albert Victor, Duke of Clarence and Avondale
Prince Albert Victor, Duke of Clarence and Avondale (Albert Victor Christian Edward; 8 January 1864 – 14 January 1892), was the eldest child of the Prince and
Princess of Wales (later King Edward VII and Queen Alexandra) and grandson of the reigning British monarch, Queen Victoria. From the time of his birth, he was
second in the line of succession to the British throne, but never became king because he died before his father and grandmother.
</item 26>

<item 27>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 27>

<item 28>
Athanasius of Alexandria
However Cornelius Clifford places his birth no earlier than 296 and no later than 298, based on the fact that Athanasius indicates no first hand recollection of
the Maximian persecution of 303, which he suggests Athanasius would have remembered if he had been ten years old at the time. Secondly, the Festal Epistles
state that the Arians had accused Athanasius, among other charges, of not having yet attained the canonical age (30) and thus could not have been properly
ordained as Patriarch of Alexandria in 328. The accusation must have seemed plausible. The Orthodox Church places his year of birth around 297.
</item 28>

<item 29>
Imperial Palace (novel)
Published in 1930, the year before Bennett's death, the novel follows the daily workings of a hotel modelled on the Savoy Hotel in London. The central
character, Evelyn Orcham, is the director of the hotel.
</item 29>

<item 30>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 30>

<item 31>
Louis, Duke of Burgundy
Louis, Duke of Burgundy and later Dauphin of France (16 August 1682 – 18 February 1712) was the eldest son of Louis, Grand Dauphin, and father of Louis XV, and
briefly heir-apparent to the throne from his father's death in April 1711 to his own death 10 months later. Until he became the official Dauphin of France upon
his father's death in 1711, he was known as Le Petit Dauphin to distinguish him from his father, who was known as "le Grand Dauphin". His legitimate male
progeny died out in 1883.
</item 31>

<item 32>
The Prince and the Pauper
The Prince and the Pauper is a novel by American author Mark Twain. It was first published in 1881 in Canada, before its 1882 publication in the United States.
The novel represents Twain's first attempt at historical fiction. Set in 1547, it tells the story of two young boys who are identical in appearance: Tom Canty,
a pauper who lives with his abusive father in Offal Court off Pudding Lane in London, and Prince Edward, son of King Henry VIII.
</item 32>

<item 33>
San Francesco al Prato Resurrection
The San Francesco al Prato Resurrection is a painting by the Italian Renaissance painter Pietro Perugino, dating to c. 1499. It is housed in the Pinacoteca
Vaticana, Rome.
</item 33>

<item 34>
Franck Proust
Franck Proust (born 2 May 1963, in Poitiers) is a French politician of the Union for a Popular Movement and member of the European Parliament since 2011, first
vice-chair of the French EPP Group delegation in the European Parliament. He is first deputy mayor of Nîmes. Being originally an entrepreneur, he is also an
insurance agent in Nîmes.
</item 34>

<item 35>
John I, Count of Foix
John I, Count of Foix also known as "Jean de Foix-Grailly" (1382 – 4 May 1436) was Count of Foix from 1428 until his death in 1436. He succeeded his mother
Isabella, Countess of Foix. His father was Archambaud de Grailly.
</item 35>

<item 36>
Primus inter pares
Primus inter pares (Ancient Greek: Πρῶτος μεταξὺ ἴσων, prōtos metaxỳ ísōn) is a Latin phrase meaning first among equals. It is typically used as an honorary
title for those who are formally equal to other members of their group but are accorded unofficial respect, traditionally owing to their seniority in office.
Historically, the princeps senatus of the Roman Senate was such a figure and initially bore only the distinction that he was allowed to speak first during
debate. Also, Constantine the Great was given the role of primus inter pares. However, the term is also often used ironically or self - deprecatingly by leaders
with much higher status as a form of respect, camaraderie, or propaganda. After the fall of the Republic, Roman emperors initially referred to themselves only
as princeps despite having power of life and death over their ``fellow citizens ''.
</item 36>

<item 37>
Giovanni Cifolelli
Giovanni Cifolelli was an Italian mandolin virtuoso and dramatic composer whose date and place of birth are unknown. In 1764 he made his appearance in Paris as
a mandolin virtuoso and was highly esteemed, both as a performer and teacher. He published his "Method for the mandolin" while residing in Paris, which met with
great success throughout France, being the most popular of its period.
</item 37>

<item 38>
Late Middle Ages
The main representatives of the new style, often referred to as ars nova as opposed to the ars antiqua, were the composers Philippe de Vitry and Guillaume de
Machaut. In Italy, where the Provençal troubadours had also found refuge, the corresponding period goes under the name of trecento, and the leading composers
were Giovanni da Cascia, Jacopo da Bologna and Francesco Landini. Prominent reformer of Orthodox Church music from the first half of 14th century was John
Kukuzelis; he also introduced a system of notation widely used in the Balkans in the following centuries.
</item 38>

<item 39>
Charles Chauncey Burr
Charles Chauncey Burr (1817–1883) was an American journalist, author, and publisher. A native of Maine, he became an intimate friend of Edgar Allan Poe and his
family, and published a number of magazines and newspapers.
</item 39>

<item 40>
Švitrigaila
Švitrigaila was born to Algirdas, Grand Duke of Lithuania, and his second wife Uliana of Tver. His date of birth is unknown, but it is believed that he was the
youngest or second youngest son of Algirdas. He first appeared in politics in October 1382 when he witnessed the Treaty of Dubysa between his elder brother
Jogaila and the Teutonic Knights. Historians believe that would indicate that at the time Švitrigaila was no younger than 12 which would put his date of birth
sometime before 1370. In a complaint submitted to the Council of Florence, Švitrigaila claimed that he and Jogaila were favorite sons of Algirdas. Before his
death in 1377, Algirdas transferred his throne to Jogaila but made him swear to make Švitrigaila his heir. Jogaila's representatives did not outright deny the
arrangement and instead claimed that it had been modified by mutual agreement between the brothers.
</item 40>

<item 41>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 41>

<item 42>
Pier Angelo Manzolli
Pier Angelo Manzolli was a name used for the author of the book "Zodiacus vitae", who is believed to be the Neapolitan poet Marcello Stellato, in Latin
Marcellus Palingenius Stellatus (born ca. 1500 - died in Cesena before 1551).
</item 42>

<item 43>
Vincenzo Peruggia
Vincenzo Peruggia (October 8, 1881 -- October 8, 1925) was an Italian thief, most famous for stealing the Mona Lisa on 21 August 1911. Born in Dumenza, Varese,
Italy, he died in Saint - Maur - des - Fossés, France.
</item 43>

<item 44>
Prisdang
Prince Prisdang was born in Bangkok, as Prince Prisdang Chumsai, a grandson of Rama III. He was educated in Singapore and in England, subsequently graduated
with all the top awards from King's College London in 1876. The event was reported in "The Times" of London on 7 July that year.
</item 44>

<item 45>
The Dice Spelled Murder
The Dice Spelled Murder, by American novelist Al Fray, was published in 1957 by Dell Publishing Company, Inc. as a Dell (paperback) First Edition. The jacket
notes
</item 45>

<item 46>
Maria Landi
Maria Landi (15?? – 19 January 1599), was a consort of Monaco by marriage to Ercole Grimaldi, Lord of Monaco.
</item 46>

<item 47>
Princeps pastorum
Princeps pastorum (Latin for 'Prince of the shepherds') is the title of an encyclical letter promulgated by Pope John XXIII on 28 November 1959. It is derived
from a biblical passage: I Peter 5:4. In its English translation the letter opens with the phrase "On the day when "the Prince of the shepherds" entrusted to Us
His lambs and sheep". It refers to Jesus Christ.
</item 47>

<item 48>
Andries de Graeff
Free Imperial Knight Andries de Graeff (19 February 1611 – 30 November 1678) was a very powerful member of the Amsterdam branch of the De Graeff - family during
the Dutch Golden Age. He became a mayor of Amsterdam and a powerful Amsterdam regent after the death of his older brother Cornelis de Graeff. Like him and their
father Jacob Dircksz de Graeff he opposed the house of Orange. In the mid-17th century he controlled the finances and politics.
</item 48>

<item 49>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 49>

<item 50>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 50>

<item 51>
Antonio Tosti
Antonio Tosti (4 October 1776 – 20 March 1866) was Catholic Cardinal-Priest of San Pietro in Montorio in Rome and later Camerlengo of the Sacred College of
Cardinals and Librarian of the Vatican Library.
</item 51>

<item 52>
Geng Jimao
Geng Jimao or Keng Chi-mao (; died 1671) was a Chinese prince and military leader, inheriting the title of "Jingnan Prince" (Jingnan wang [靖南王] meaning "Prince
who pacifies the South") from his father Geng Zhongming, along with his lands, and passing it on, in his turn to his son Geng Jingzhong.
</item 52>

<item 53>
Hieronymus of Cardia
He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one
of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
</item 53>

<item 54>
Philippe I, Duke of Orléans
Philippe, Duke of Orléans (21 September 1640 – 9 June 1701) was the younger son of Louis XIII of France and his wife, Anne of Austria. His older brother was the
famous "Sun King", Louis XIV. Styled Duke of Anjou from birth, Philippe became Duke of Orléans upon the death of his uncle Gaston in 1660. In 1661, Philippe
also received the dukedoms of Valois and Chartres. Following Philippe's victory in battle in 1671, Louis XIV added the dukedom of Nemours, the marquisates of
Coucy and Folembray, and the countships of Dourdan and Romorantin. During the reign of his brother he was known simply as "Monsieur", the traditional style at
the court of France for the younger brother of the king.
</item 54>

<item 55>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 55>

<item 56>
Suicide of Phoebe Prince
Prince had moved from Ireland to South Hadley, in the U.S. state of Massachusetts. Her suicide, after suffering months of bullying from school classmates,
brought international attention to the problem of bullying in American schools. In March 2010, a state anti-bullying task force was set up as a result of her
death. The Massachusetts legislation was signed into law on May 3, 2010.
</item 56>

<item 57>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 57>

<item 58>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 58>

<item 59>
Porrex II
Porrex II was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Millus and he was
succeeded by his son, Cherin.
</item 59>

<item 60>
Augusto Graziani
Augusto Graziani (4 May 1933 – 5 January 2014) was an Italian economist, Professor in Political Economy at University la Sapienza, most known for his
contribution to monetary economics in founding monetary circuit theory.
</item 60>

<item 61>
Gaius Julius Priscus
Priscus was born in the Roman province of Syria, possibly in Damascus, son of a Julius Marinus a local Roman citizen, possibly of some importance. The name of
his mother is unknown, but his brother was Marcus Julius Philippus, later the Roman Emperor known as "Philip the Arab".
</item 61>

<item 62>
Giovanni Pisano
Born in Pisa, Giovanni Pisano was the son of the famous sculptor Nicola Pisano. He received his training in the workshop of his father and in 1265–1268 he
worked with his father on the pulpit in Siena Cathedral. His next major work with his father was the fountain "Fontana Maggiore" in Perugia (completed 1278).
Nicola Pisano is thought to have died either around 1278 or in 1284 when Giovanni took up residence in Siena. These first works were made in Nicola's style and
it is difficult to separate the contributions of the two artists. However the "Madonna with Child" can be attributed with certainty to Giovanni, showing a new
style with a certain familiarity between Mother and Child.
</item 62>

<item 63>
Infante Henrique, Duke of Coimbra
D. Infante Henrique, Duke of Coimbra (6 November 1949 – 14 February 2017) was an Infante of Portugal and a member of the former Portuguese Royal Family as the
youngest son of Duarte Nuno, Duke of Braganza, and Princess Maria Francisca of Orléans-Braganza. Infante Henrique was fifth in the line of succession to the
former Portuguese throne at the time of his death. His elder brother, Duarte Pio, Duke of Braganza, is head of the House of Braganza, which ruled Portugal until
1910.
</item 63>

<item 64>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 64>

<item 65>
Frédéric Chopin
At the funeral of the tenor Adolphe Nourrit in Paris in 1839, Chopin made a rare appearance at the organ, playing a transcription of Franz Schubert's lied Die
Gestirne. On 26 July 1840 Chopin and Sand were present at the dress rehearsal of Berlioz's Grande symphonie funèbre et triomphale, composed to commemorate the
tenth anniversary of the July Revolution. Chopin was reportedly unimpressed with the composition.
</item 65>

<item 66>
Vincent Voiture
Vincent Voiture (24 February 1597 – 26 May 1648), French poet and writer of prose, was the son of a rich wine merchant of Amiens. He was introduced by a
schoolfellow, the count Claude d'Avaux, to Gaston, Duke of Orléans, and accompanied him to Brussels and Lorraine on diplomatic missions.
</item 66>

<item 67>
Prizes (novel)
Prizes is a 1995 novel written by Erich Segal. It tells stories of three principal characters: Adam Coopersmith (a genius immunologist), Sandy Raven (a cell
biologist bitter from betrayal), and Isabel Da Costa (a child prodigy who goes on to win a Nobel Prize in Physics).
</item 67>

<item 68>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 68>

<item 69>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 69>

<item 70>
And Then You Die
And Then You Die is a novel by Michael Dibdin, and is the eighth entry in the popular Aurelio Zen series.
</item 70>

<item 71>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 71>

<item 72>
David Chavchavadze
Prince David Chavchavadze (May 20, 1924 – October 5, 2014) was an American author and a former Central Intelligence Agency (CIA) officer of Georgian-Russian
origin.
</item 72>

<item 73>
Alboin
However, the "Prosopography of the Later Roman Empire" interprets events and sources differently, believing that Alboin married Chlothsind when already a king
in or shortly before 561, the year of Chlothar's death.
</item 73>

<item 74>
Friedrich Christian, Margrave of Meissen
Albert Leopold Friedrich Christian Sylvester Anno Macarius, Prince of Saxony, Duke of Saxony, Margrave of Meissen (31 December 1893 – 9 August 1968) was the
second son of Frederick Augustus III, the last reigning king of Saxony before the abolition of the monarchy in 1918. Upon his father's death in 1932, he became
the head of the Royal House of Saxony. He was Captain à la suite in the Royal Bulgarian Infantry, and Grand Master of the Order of the Rue Crown, and also a
Knight in the Order of the Black Eagle and Knight Grand Cross in the Sovereign Military Order of Malta. As head of the House of Wettin after 1932, he styled
himself as "Friedrich Christian, Margrave of Meissen".
</item 74>

<item 75>
Grimaldo Canella
Grimaldo Canella (d. c. 1184) was the youngest son of Otto Canella and Consul of Genoa in 1162, 1170, and 1184. He later served as an ambassador to the Holy
Roman Empire of Frederick Barbarossa.
</item 75>

<item 76>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 76>

<item 77>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 77>

<item 78>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 78>

<item 79>
Kaributas
Kaributas was born some time after 1350 (exact date is unknown) to Algirdas of Lithuania and Uliana of Tver. Born a pagan, around 1380 he was baptised in the
Orthodox rite and became the prince of Severian Novgorod. He adopted the Christian name of Dmitry and hence is sometimes referred to as Dmitry Korybut (a
combination of his Slavicised Lithuanian name Kaributas and his Christian name). He appeared in politics during the Lithuanian Civil War (1381–1384) when he
supported his brother Jogaila against his uncle Kęstutis and cousin Vytautas. In 1382 he began a rebellion in Severian Novgorod, engaging Kęstutis' forces so
that Jogaila could attack and capture lightly guarded Vilnius, capital of the Grand Duchy. He also witnessed the Treaty of Dubysa with the Teutonic Knights.
</item 79>

<item 80>
Consort Chen Farong
Emperor Ming died in 472, and was succeeded by his son Liu Yu (Emperor Houfei). Because Liu Zhun, as the emperor's brother, carried the title of Prince of
Ancheng, Consort Chen was honored as the Princess Dowager of Ancheng. After the impulsive and violent Emperor Houfei was assassinated in 477, the general Xiao
Daocheng effectively took over the government and made Liu Zhun a puppet emperor. Consort Chen, as the emperor's mother, was honored as "Consort Dowager" (皇太妃)
but not as empress dowager—that title belonged to Emperor Ming's wife Empress Wang. Xiao forced Emperor Shun to yield the throne to him in 479, ending Liu Song
and starting Southern Qi, and Emperor Shun was created the Prince of Ruyin. Accordingly, Consort Chen became known as the Princess Dowager of Ruyin. Later that
year, the former Emperor Shun was killed by soldiers who were supposed to protect him, and Xiao then ordered a general killing of the Liu clan. It appeared
unlikely that Consort Chen would have been killed in the slaughter, although it is not known when she died.
</item 80>

<item 81>
Mahmoud Mirza
Mahmoud Mirza (9 October 1905 – 2 July 1988) Iranian prince of Qajar Dynasty, was the son of Mohammad Ali Shah Qajar.
</item 81>

<item 82>
Luciano Comella
Luciano Francisco Comella (1751–1812) was a Spanish playwright. Author of more than two hundred plays, he was one of the most prolific dramatists of the late
eighteenth century.
</item 82>

<item 83>
Xiao Zixian
Xiao Zixian (, 489–537), courtesy name Jingyang (景陽), formally Viscount Jiao of Ningdu (寧都驕子), was a historian and author, best known for producing the "Book of
Qi".
</item 83>

<item 84>
Liu Piguang
Liu Piguang (; died 154 BC) was the ninth son of Liu Fei and grandson of Emperor Gaozu of Han. When Liu Ze, Prince of Qi, died without an heir in 165 BC,
Emperor Wen of Han divided the Qi territory in the land among the living sons of Liu Fei. In 164, Piguang was named Prince of Jinan and received part of the
former Qi land. In 154 BC, he joined the Rebellion of the Seven States initiated by Liu Pi, Prince of Wu. Piguang was defeated and killed in battle with
generals Dou Ying and Zhou Yafu. His land was returned to Han and his title was abolished.
</item 84>

<item 85>
Duilio Arigoni
Duilio Arigoni (born December 6, 1928) is a Swiss chemist and Emeritus Professor at ETH Zurich. He has worked on the biosynthetic pathways of many organic
natural substances.
</item 85>

<item 86>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 86>

<item 87>
Pruno (Cilento)
Pruno is a forest in the Campania region of southern Italy. It is the largest woodlands of central Cilento region. The hamlets ("frazioni") with this name are
situated in the municipalities of Laurino, Valle dell'Angelo and Piaggine, and are considered a singular village.
</item 87>

<item 88>
Pyrrhic victory
"Pyrrhic victory" is named after King Pyrrhus of Epirus, whose army suffered irreplaceable casualties in defeating the Romans at the Battle of Heraclea in 280
BC and the Battle of Asculum in 279 BC, during the Pyrrhic War. After the latter battle, Plutarch relates in a report by Dionysius:
</item 88>

<item 89>
Giovanni Battista Lampugnani
Giovanni Battista Lampugnani (c. 1708 – 2 June 1786) was an Italian composer, born in Milan. He studied in Naples where he made his debut as a composer of opera
in 1732. In 1743 he went to London to take over the Opera from Baldassare Galuppi at the King's Theatre, but he soon returned to Milan. Lampugnani later became
the "maestro al cembalo" (meaning "master of the harpsichord") in 1779 at the Teatro alla Scala.
</item 89>

<item 90>
Afonso, Duke of Porto
Infante D. Afonso of Braganza, Duke of Porto (; 31 July 1865 in Palace of Ajuda, Lisbon – 21 February 1920 in Naples, Italy) was a Portuguese Infante of the
House of Braganza, the son of King Dom Luis I of Portugal and his wife, Dona Maria Pia of Savoy. From 1908 to the abolition of the Portuguese Monarchy in 1910
he was the Prince Royal of Portugal as heir presumptive to his nephew, King Dom Manuel II.
</item 90>

<item 91>
Pedrito el Drito
One of the most enduring characters in the history of Italian comics, Pedrito el Drito was created by Terenghi in 1952, making his first appearances as a naive
cowboy in the appendix to comic books "Forza John!" and "Rocky Rider". Promoted sheriff, in 1953 his stories started being regularly published on the comic
magazines "Il Monello" and "Intrepido". In the 1990s the comic series was published in "Corriere dei Piccoli" and "Lupo Alberto". In spite of its western
setting, the series was built as a humorous family saga based on the typical characters of an aggressive wife and a henpecked husband.
</item 91>

<item 92>
Delio Tessa
Delio Tessa (18 November 1886 – 21 September 1939) was an Italian poet from Milan. He is the most renowned writer in the Milanese dialect after Carlo Porta. The
originality of his poetry stands mostly in his expressionism and his satirical (both sad and ironical) way to depict Death. His masterpiece is "L'è el dì di
Mort, alegher!" ("It's the day of the Dead, be happy!", a collection of his lyrics, 1932). Stylistically, he uses massively "enjambements" and parentheticals;
he mixes Milanese dialect (a dialect of Western Lombard language spoken in the city and in the Hinterland) with Italian and foreign languages such as French and
English, making them rhyme, too.
</item 92>

<item 93>
An Essay on Criticism
An Essay on Criticism is one of the first major poems written by the English writer Alexander Pope (1688 -- 1744). It is the source of the famous quotations
``To err is human, to forgive divine ''and`` A little learning is a dang'rous thing,'' frequently misquoted as ``A little knowledge is a dang'rous thing. ''It
first appeared in 1711 after having been written in 1709, and it is clear from Pope's correspondence that many of the poem's ideas had existed in prose form
since at least 1706. Composed in heroic couplets (pairs of adjacent rhyming lines of iambic pentameter) and written in the Horatian mode of satire, it is a
verse essay primarily concerned with how writers and critics behave in the new literary commerce of Pope's contemporary age. The poem covers a range of good
criticism and advice, and represents many of the chief literary ideals of Pope's age.
</item 93>

<item 94>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 94>

<item 95>
Christopher Robin Milne
Christopher Robin Milne (21 August 1920 – 20 April 1996) was an English bookseller and the only son of author A. A. Milne. As a child, he was the basis of the
character Christopher Robin in his father's Winnie-the-Pooh stories and in two books of poems.
</item 95>

<item 96>
Bernard of Saxe-Weimar
Bernard of Saxe-Weimar (; 16 August 160418 July 1639) was a German prince and general in the Thirty Years' War.
</item 96>

<item 97>
Charles Goring, 2nd Earl of Norwich
Charles Goring, 2nd Earl of Norwich (1615 – 3 March 1671) was an English soldier and aristocrat, the second son of Sir George Goring. Like his father and
brother, he fought for the King in the English Civil War, being colonel of a regiment of horse at the Battle of Langport in 1645. After the death of his elder
brother, General Lord Goring in 1658, he was styled Lord Goring. He married Alice, relict of Thomas Baker esquire of Forest House (afterwards named Goring
House), in Leyton, Essex, the eldest daughter of Robert Leman of Brightwell, Suffolk in 1659, and inherited his father's estate and titles in 1663. The 2nd Earl
died without issue in 1671 and all his titles became extinct. His tomb is in the Parish Church of St Mary the Virgin, Leyton, then in the county of Essex.
</item 97>

<item 98>
Giuseppe Pella
Giuseppe Pella (18 April 1902 – 31 May 1981) was an Italian Christian Democratic politician who served as the 31st Prime Minister of Italy from 1953 to 1954. He
was also President of the European Parliament from 1954 to 1956 after the death of Alcide De Gasperi. His economic and monetary policies in the ministry of
finance based Italian reconstruction solidly on the best liberal traditions of Western capitalism.
</item 98>

<item 99>
Peter Altenberg
Peter Altenberg (9 March 1859 – 8 January 1919) was a writer and poet from Vienna, Austria. He was key to the genesis of early modernism in the city.
</item 99>

<item 100>
Gongbo
Gongbo (, died 845 BC) was the third ruler of the ancient Chinese state of Qin, founded when his grandfather Feizi was granted a small fief at Qin by King Xiao
of Zhou. Gongbo succeeded his father, the Marquis of Qin, who died in 848 BC, and ruled for three years. He died in 845 BC and was succeeded by his son Qin
Zhong.
</item 100>
=== END ITEM id=176aa17a451ecbeb ===
