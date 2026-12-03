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

=== ITEM id=9ed3b621fc3013fc ===
Gold sentences and facts:
Sentence 0: In winter, the Piedmont is colder than the coast, with temperatures usually averaging in the upper 40s–lower 50s °F (8–12 °C) during the day and often dropping below the freezing point at night. The region averages around 3–5 in (8–13 cm) of snowfall annually in the Charlotte area, and slightly more north toward the Virginia border. The Piedmont is especially notorious for sleet and freezing rain. Freezing rain can be heavy enough to snarl traffic and break down trees and power lines. Annual precipitation and humidity are lower in the Piedmont than in the mountains or the coast, but even at its lowest, the average is 40 in (1,020 mm) per year.
  Fact 0.0: In winter, the Piedmont is colder than the coast.
  Fact 0.1: In winter, Piedmont temperatures usually average in the upper 40s to lower 50s F (8-12 C) during the day.
  Fact 0.2: In winter, Piedmont temperatures often drop below the freezing point at night.
  Fact 0.3: The Piedmont region averages around 3-5 in (8-13 cm) of snowfall annually in the Charlotte area.
  Fact 0.4: The Piedmont region averages slightly more snowfall north toward the Virginia border.
  Fact 0.5: The Piedmont is especially notorious for sleet and freezing rain.
  Fact 0.6: Freezing rain can be heavy enough to snarl traffic and break down trees and power lines.
  Fact 0.7: Annual precipitation and humidity are lower in the Piedmont than in the mountains or the coast.
  Fact 0.8: Even at its lowest, the Piedmont's average annual precipitation is 40 in (1,020 mm) per year.
Sentence 1: WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair Telecable, Inc.
  Fact 1.0: WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia.
  Fact 1.1: WUSH serves Hampton Roads.
  Fact 1.2: WUSH is owned and operated by Sinclair Telecable, Inc.
Sentence 2: Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox River, and the Chickahominy River.
  Fact 2.0: Richmond is located at 37°32′N 77°28′W.
  Fact 2.1: Richmond's coordinates are given as 37.533°N 77.467°W and (37.538, -77.462).
  Fact 2.2: According to the United States Census Bureau, Richmond has a total area of 62 square miles (160 km2).
  Fact 2.3: Of Richmond's total area, 60 square miles (160 km2) is land.
  Fact 2.4: 2.7 square miles (7.0 km2) of Richmond, which is 4.3%, is water.
  Fact 2.5: Richmond is located in the Piedmont region of Virginia.
  Fact 2.6: Richmond is located at the highest navigable point of the James River.
  Fact 2.7: The Piedmont region is characterized by relatively low, rolling hills.
  Fact 2.8: The Piedmont region lies between the low, sea level Tidewater region and the Blue Ridge Mountains.
  Fact 2.9: Significant bodies of water in the Piedmont region include the James River, the Appomattox River, and the Chickahominy River.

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
Philadelphia
The January daily average is 33.0 °F (0.6 °C), though, in a normal winter, the temperature frequently rises to 50 °F (10 °C) during thaws and dips to 10 °F (−12
°C) for 2 or 3 nights. July averages 78.1 °F (25.6 °C), although heat waves accompanied by high humidity and heat indices are frequent; highs reach or exceed 90
°F (32 °C) on 27 days of the year. The average window for freezing temperatures is November 6 thru April 2, allowing a growing season of 217 days. Early fall
and late winter are generally dry; February's average of 2.64 inches (67 mm) makes it the area's driest month. The dewpoint in the summer averages between 59.1
°F (15 °C) to 64.5 °F (18 °C).
</item 2>

<item 3>
Victoria (Australia)
The Mallee and upper Wimmera are Victoria's warmest regions with hot winds blowing from nearby semi-deserts. Average temperatures exceed 32 °C (90 °F) during
summer and 15 °C (59 °F) in winter. Except at cool mountain elevations, the inland monthly temperatures are 2–7 °C (4–13 °F) warmer than around Melbourne (see
chart). Victoria's highest maximum temperature since World War II, of 48.8 °C (119.8 °F) was recorded in Hopetoun on 7 February 2009, during the 2009
southeastern Australia heat wave.
</item 3>

<item 4>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 4>

<item 5>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 5>

<item 6>
North Carolina
The Appalachian Mountains are the coolest area of the state, with temperatures averaging in the low 40s and upper 30s °F (6–3 °C) for highs in the winter and
falling into the low 20s °F (−5 °C) or lower on winter nights. Relatively cool summers have temperatures rarely rising above 80 °F (27 °C). Average snowfall in
many areas exceeds 30 in (76 cm) per year, and can be heavy at the higher elevations; for example, during the Blizzard of 1993 more than 60 in (152 cm) of snow
fell on Mount Mitchell over a period of three days. Mount Mitchell has received snow in every month of the year.
</item 6>

<item 7>
New York City
Winters are cold and damp, and prevailing wind patterns that blow offshore minimize the moderating effects of the Atlantic Ocean; yet the Atlantic and the
partial shielding from colder air by the Appalachians keep the city warmer in the winter than inland North American cities at similar or lesser latitudes such
as Pittsburgh, Cincinnati, and Indianapolis. The daily mean temperature in January, the area's coldest month, is 32.6 °F (0.3 °C); however, temperatures usually
drop to 10 °F (−12 °C) several times per winter, and reach 50 °F (10 °C) several days each winter month. Spring and autumn are unpredictable and can range from
chilly to warm, although they are usually mild with low humidity. Summers are typically warm to hot and humid, with a daily mean temperature of 76.5 °F (24.7
°C) in July and an average humidity level of 72%. Nighttime conditions are often exacerbated by the urban heat island phenomenon, while daytime temperatures
exceed 90 °F (32 °C) on average of 17 days each summer and in some years exceed 100 °F (38 °C).
</item 7>

<item 8>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 8>

<item 9>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 9>

<item 10>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 10>
=== END ITEM id=9ed3b621fc3013fc ===

=== ITEM id=195f6da509bcbf21 ===
Gold sentences and facts:
Sentence 0: Narraguagus Jr/Sr High School is a regional secondary school in Harrington, Maine providing education to the communities of Addison, Cherryfield, Columbia, Columbia Falls, Harrington, and Milbridge. The school is operated by Maine School Administrative District 37 and is named for the Narraguagus River, which flows through the towns of Cherryfield and Milbridge.
  Fact 0.0: Narraguagus Jr/Sr High School is a regional secondary school in Harrington, Maine.
  Fact 0.1: Narraguagus Jr/Sr High School provides education to the communities of Addison, Cherryfield, Columbia, Columbia Falls, Harrington, and Milbridge.
  Fact 0.2: Narraguagus Jr/Sr High School is operated by Maine School Administrative District 37.
  Fact 0.3: Narraguagus Jr/Sr High School is named for the Narraguagus River.
  Fact 0.4: The Narraguagus River flows through the towns of Cherryfield and Milbridge.
Sentence 1: Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
  Fact 1.0: Alcohol may be sold between the hours of 5am and 1am each day of the week.
  Fact 1.1: On New Year's Day, alcohol may be sold until 2 a.m.

Retrieved items:
<item 1>
Alcohol laws of Kansas
In response to the National Minimum Drinking Age Act in 1984, which reduced by 10% the federal highway funding of any state which did not have a minimum
drinking age of 21, the Kansas Legislature raised the drinking age from 18 to 21, effective January 1, 1985. Previously, the drinking age for CMB was 18.
Persons under 21 are prohibited from purchasing or possessing any type of alcohol, from consuming alcohol for anything other than religious or prescribed
medicinal purposes, or from having a blood alcohol level of more than. 02%. There is exception for parents wishing to provide their own child CMB under K.S.A.
41 - 727 (e).
</item 1>

<item 2>
Legal drinking age
The minimum age to purchase and consume varies, but the most common age is 18 years. However, in North America the age limits varies between 18 and 21 years of
age. Throughout the United States the minimum legal age to purchase any alcoholic beverage from a shop, supermarket, liquor store, bar, club or any other
licensed premises is 21 years of age. In Canada each province can decide which minimum age limit is to be set to buy or consume alcohol. Most provinces have a
minimum age of 19 years, while Alberta, Manitoba and Quebec have set a minimum age of 18 years. In South America all countries have set a minimum purchase age
of 18 years, except for Guyana where minors aged 16 or 17 may consume a glass of beer, wine or cider in a restaurant provided they buy a meal, and Paraguay the
only country with a minimum legal purchase and drinking age of 20 years.
</item 2>

<item 3>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 3>

<item 4>
Early College High School (Salem, Oregon)
Early College High School is a high school in Salem, Oregon, United States that allows high school students to pursue college education early, similar to dual
enrollment programs. When the students begin their junior year they enter cohort 2, which means that they are starting half college classes and half high school
classes. By the time the student is in their senior year they are expected to be in cohort 3 (taking all college classes). Early College High School is located
on the campus of Chemeketa Community College.
</item 4>

<item 5>
Alcohol laws of New York
In response to the National Minimum Drinking Age Act in 1984, which reduced by up to 10% the federal highway funding of any state which did not have a minimum
purchasing age of 21, the New York Legislature raised the drinking age from 19 to 21, effective December 1, 1985. (The drinking age had been 18 for many years
before the first raise in 1982, to 19.) Persons under 21 are prohibited from purchasing alcohol or possessing alcohol with the intent to consume, unless the
alcohol was given to that person by their parent or legal guardian. There is no law prohibiting where people under 21 may possess or consume alcohol that was
given to them by their parents. Persons under 21 are prohibited from having a blood alcohol level of 0.02% or higher while driving.
</item 5>

<item 6>
Westerly High School
Westerly High School is a public high school located in Westerly, Rhode Island, United States. The school is part of Westerly Public Schools.
</item 6>

<item 7>
Narraguagus Jr/Sr High School
Narraguagus Jr/Sr High School is a regional secondary school in Harrington, Maine providing education to the communities of Addison, Cherryfield, Columbia,
Columbia Falls, Harrington, and Milbridge. The school is operated by Maine School Administrative District 37 and is named for the Narraguagus River, which flows
through the towns of Cherryfield and Milbridge.
</item 7>

<item 8>
McNary High School
McNary High School is a public high school located in Keizer, Oregon, United States. It is named for Charles L. McNary, a U.S. Senator who was from the Keizer
area.
</item 8>

<item 9>
Mount View High School (Maine)
Mount View High School is a public high school located in Thorndike, Maine, United States. The school is a part of Maine School Administrative District 3, and
serves students from the towns of Brooks, Freedom, Jackson, Knox, Liberty, Monroe, Montville, Thorndike, Troy, Unity and Waldo.
</item 9>

<item 10>
Alcohol laws of Maine
Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
</item 10>
=== END ITEM id=195f6da509bcbf21 ===

=== ITEM id=0b4643758625a2ac ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.2: Ibn Saud united the four regions into a single state.
  Fact 0.3: Ibn Saud united the regions through a series of conquests beginning in 1902.
  Fact 0.4: The first of these conquests, in 1902, was the capture of Riyadh.
  Fact 0.5: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.6: Saudi Arabia has since been an absolute monarchy.
  Fact 0.7: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.8: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.9: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 0.10: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.11: This name refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.12: Al-Masjid al-Haram and Al-Masjid an-Nabawi are the two holiest places in Islam.
  Fact 0.13: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.14: As of 2013, 20 million of the population were Saudi nationals.
  Fact 0.15: As of 2013, 8 million of the population were foreigners.
  Fact 0.16: As of 2017, the population is 33 million.
  Fact 0.17: The state's official language is Arabic.
Sentence 1: Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
  Fact 1.0: The term 'Near East' fell into disgrace in diplomatic and military circles.
  Fact 1.1: The term 'Middle East' subsequently prevailed.
  Fact 1.2: 'Near East' continues in some circles at the discretion of the defining agency or academic department.
  Fact 1.3: The Near East and the Middle East are not generally considered distinct regions as they were at their original definition.
Sentence 2: Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas. However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the Persian Gulf.
  Fact 2.0: Desalination is an artificial process converting saline water (generally sea water) to fresh water.
  Fact 2.1: The most common desalination processes are distillation and reverse osmosis.
  Fact 2.2: Desalination is currently expensive compared to most alternative sources of water.
  Fact 2.3: Only a very small fraction of total human use is satisfied by desalination.
  Fact 2.4: Desalination is usually only economically practical for high-valued uses, such as household and industrial uses, in arid areas.
  Fact 2.5: There is growth in desalination for agricultural use.
  Fact 2.6: There is growth in desalination for highly populated areas such as Singapore or California.
  Fact 2.7: The most extensive use of desalination is in the Persian Gulf.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia is north of Yemen.
  Fact 3.4: Saudi Arabia has extensive coastlines on the Persian Gulf and Red Sea.
  Fact 3.5: These coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 3.6: Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 3.7: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.8: The exact size of Saudi Arabia remains unknown because of the undefined boundaries.
  Fact 3.9: The Republic of Yemen was formerly two separate countries.
  Fact 3.10: The two former countries were the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.11: The Saudi government estimates the country's area at 2,217,949 square kilometres.
  Fact 3.12: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 3.13: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 3.14: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas.
  Fact 3.15: In the early 1990s, population distribution varied greatly among the densely populated interior oases.
  Fact 3.16: In the early 1990s, population distribution varied greatly among the vast, almost empty deserts.

Retrieved items:
<item 1>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 1>

<item 2>
Tallebudgera Creek Dam
The Tallebudgera Creek Dam, or colloquially Tally Dam, is a decommissioned embankment dam across the upper reaches of the Tallebudgera Creek, located in the
South East region of Queensland, Australia. The initial purpose of the dam from its establishment until its decommissioning during the 1970s was for the supply
of potable water to the Gold Coast region. There is no public access to the dam.
</item 2>

<item 3>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 3>

<item 4>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 4>

<item 5>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 5>

<item 6>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 6>

<item 7>
Cotton
Successful cultivation of cotton requires a long frost-free period, plenty of sunshine, and a moderate rainfall, usually from 600 to 1,200 mm (24 to 47 in).
Soils usually need to be fairly heavy, although the level of nutrients does not need to be exceptional. In general, these conditions are met within the
seasonally dry tropics and subtropics in the Northern and Southern hemispheres, but a large proportion of the cotton grown today is cultivated in areas with
less rainfall that obtain the water from irrigation. Production of the crop for a given year usually starts soon after harvesting the preceding autumn. Cotton
is naturally a perennial but is grown as an annual to help control pests. Planting time in spring in the Northern hemisphere varies from the beginning of
February to the beginning of June. The area of the United States known as the South Plains is the largest contiguous cotton-growing region in the world. While
dryland (non-irrigated) cotton is successfully grown in this region, consistent yields are only produced with heavy reliance on irrigation water drawn from the
Ogallala Aquifer.
</item 7>

<item 8>
Shamal (wind)
A shamal (, 'north') is a northwesterly wind blowing over Iraq and the Persian Gulf states (including Saudi Arabia and Kuwait), often strong during the day, but
decreasing at night. This weather effect occurs anywhere from once to several times a year, mostly in summer but sometimes in winter. The resulting wind
typically creates large sandstorms that impact Iraq, most sand having been picked up from Jordan and Syria.
</item 8>

<item 9>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 9>

<item 10>
Rajasthan
The northwestern portion of Rajasthan is generally sandy and dry. Most of this region are covered by the Thar Desert which extends into adjoining portions of
Pakistan. The Aravalli Range does not intercept the moisture-giving southwest monsoon winds off the Arabian Sea, as it lies in a direction parallel to that of
the coming monsoon winds, leaving the northwestern region in a rain shadow. The Thar Desert is thinly populated; the town of Jodhpur is the largest city in the
desert and known as the gateway of thar desert. The desert has some major districts like Jodhpur, Jaisalmer, Barmer, Bikaner and Nagour. This area is also
important defence point of view. Jodhpur airbase is Indias largest airbase and military, BSF bases are also situated here. A single civil airport is also
situated in Jodhpur. The Northwestern thorn scrub forests lie in a band around the Thar Desert, between the desert and the Aravallis. This region receives less
than 400 mm of rain in an average year.
</item 10>

<item 11>
Normans
Norman cultural and military influence spread from these new European centres to the Crusader states of the Near East, where their prince Bohemond I founded the
Principality of Antioch in the Levant, to Scotland and Wales in Great Britain, to Ireland, and to the coasts of north Africa and the Canary Islands.
</item 11>

<item 12>
Deuteronilus Mensae
Deuteronilus Mensae is a region on Mars 937 km across and centered at . It covers 344°–325° West and 40°–48° North. Deuteronilus region lies just to the north
of Arabia Terra and is included in the Ismenius Lacus quadrangle. It is along the dichotomy boundary, that is between the old, heavily cratered southern
highlands and the low plains of the northern hemisphere. The region contains flat-topped knobby terrain that may have been formed by glaciers at some time in
the past. Deuteronilus Mensae is to the immediate west of Protonilus Mensae and Ismeniae Fossae. Glaciers persist in the region in modern times, with at least
one glacier estimated to have formed as recently as 100,000 to 10,000 years ago. Recent evidence from the radar on the Mars Reconnaissance Orbiter has shown
that parts of Deuteronilus Mensae do indeed contain ice.
</item 12>

<item 13>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 13>

<item 14>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 14>

<item 15>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 15>

<item 16>
Old Fort Providence
Old Fort Providence, located near the mouth of Yellowknife Bay, Northwest Territories, Canada, was one of the first fur trading outposts on Great Slave Lake.
Peter Pond of the North West Company first proposed trading with the Dene around Great Slave Lake in 1786. In 1789, Alexander Mackenzie initiated a period of
trade with the Yellowknives and Tłı̨chǫ (formerly known as Dogrib) Dene and instructed his assistant, Laurent Leroux, to start a trading post in this area. The
post was not a major centre for fur trading and was used primarily as a supply centre for other, more important trading posts or expeditions. It served, for
example, as a base of supply for Sir John Franklin's Coppermine expedition towards the Arctic Ocean in 1820. It was located within a productive fishery used for
generations by the Dene around Yellowknife Bay and helped supply meat and fish for traders at Great Slave Lake. The Hudson's Bay Company took over the post in
1821 after the demise of the North West Company, but the settlement was in decline and it closed in 1823.
</item 16>

<item 17>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 17>

<item 18>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 18>

<item 19>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 19>

<item 20>
Water supply and sanitation in South Africa
Total annual water withdrawal was estimated at 12.5 km3 in 2000, of which about 17% was for municipal water use. In the northern parts of the country, both
surface water and groundwater resources are nearly fully developed and utilised. In the well - watered southeastern regions of the country significant
undeveloped and little - used resources exist. The Gauteng area around Johannesburg, which is very water scarce, receives water from various dams in the area
such as the Vaal Dam and imports water from the Orange River system through the Lesotho Highlands Water Project, in particular from the Katse Dam. Cape Town
receives its drinking water from an extensive system of rivers and dams, including the Berg River Dam.
</item 20>

<item 21>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 21>

<item 22>
Valens Aqueduct
The Valens Aqueduct ( or "Bozdoğan Kemeri", meaning "Aqueduct of the Grey Falcon"; , "Agōgós tou hýdatos", meaning simply "aqueduct") is a Roman aqueduct which
was the major water-providing system of the Eastern Roman capital of Constantinople (modern Istanbul, Turkey). Completed by Roman Emperor Valens in the late 4th
century AD, it was maintained and used by the Byzantines and later the Ottomans, and remains one of the most important landmarks of the city.
</item 22>

<item 23>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 23>

<item 24>
Hellenistic period
During the Hellenistic period the importance of Greece proper within the Greek-speaking world declined sharply. The great centers of Hellenistic culture were
Alexandria and Antioch, capitals of Ptolemaic Egypt and Seleucid Syria respectively. The conquests of Alexander greatly widened the horizons of the Greek world,
making the endless conflicts between the cities which had marked the 5th and 4th centuries BC seem petty and unimportant. It led to a steady emigration,
particularly of the young and ambitious, to the new Greek empires in the east. Many Greeks migrated to Alexandria, Antioch and the many other new Hellenistic
cities founded in Alexander's wake, as far away as modern Afghanistan and Pakistan.
</item 24>

<item 25>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 25>

<item 26>
Ottoman Empire
The Ottoman Navy vastly contributed to the expansion of the Empire's territories on the European continent. It initiated the conquest of North Africa, with the
addition of Algeria and Egypt to the Ottoman Empire in 1517. Starting with the loss of Greece in 1821 and Algeria in 1830, Ottoman naval power and control over
the Empire's distant overseas territories began to decline. Sultan Abdülaziz (reigned 1861–1876) attempted to reestablish a strong Ottoman navy, building the
largest fleet after those of Britain and France. The shipyard at Barrow, England, built its first submarine in 1886 for the Ottoman Empire.
</item 26>

<item 27>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 27>

<item 28>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 28>

<item 29>
Banu Amela
They trace their genealogy back to Amela bin Saba'a bin Yashjeb bin Ya'arib bin Qahtan who left Yemen after the fourth destruction of the Marib Dam around 200
B.C. They dwelled in Jordan and Syria settling the southern highlands and eastern valley of modern Lebanon.
</item 29>

<item 30>
Cotton
Since cotton is somewhat salt and drought tolerant, this makes it an attractive crop for arid and semiarid regions. As water resources get tighter around the
world, economies that rely on it face difficulties and conflict, as well as potential environmental problems. For example, improper cropping and irrigation
practices have led to desertification in areas of Uzbekistan, where cotton is a major export. In the days of the Soviet Union, the Aral Sea was tapped for
agricultural irrigation, largely of cotton, and now salination is widespread.
</item 30>

<item 31>
Chott Melrhir
Chott Melrhir () also known as Chott Melghir or Chott Melhir is an endorheic salt lake in northeastern Algeria. It the westernmost part of a series of
depressions, which extend from the Gulf of Gabès into the Sahara. They were created between Miocene and Early Pleistocene as a result of compression
accompanying the formation of the Atlas Mountains. With the maximum area of about , Chott Melrhir is the largest lake in Algeria. It lies almost entirely below
the sea level and contains the lowest point in Algeria, . Its size varies over the year and is usually larger than from east to west. The nearby cities are
Biskra (60 km north-east), El Oued and Touggourt (85 km south).
</item 31>

<item 32>
Al Kawd
Al Kawd is a town in south-western Yemen, near Zinjibar. It is located in the Abyan Governorate and lies on the Gulf of Aden, approximately 40 kilometres by
road east of Aden. The Wadi Bana, a major river of Yemen flows into the sea to the east of the town.
</item 32>

<item 33>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 33>

<item 34>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 34>

<item 35>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 35>

<item 36>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 36>

<item 37>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 37>

<item 38>
Rajasthan
This region receives less than 400 mm of rain in an average year. Temperatures can exceed 48 °C in the summer months and drop below freezing in the winter. The
Godwar, Marwar, and Shekhawati regions lie in the thorn scrub forest zone, along with the city of Jodhpur. The Luni River and its tributaries are the major
river system of Godwar and Marwar regions, draining the western slopes of the Aravallis and emptying southwest into the great Rann of Kutch wetland in
neighboring Gujarat. This river is saline in the lower reaches and remains potable only up to Balotara in Barmer district. The Ghaggar River, which originates
in Haryana, is an intermittent stream that disappears into the sands of the Thar Desert in the northern corner of the state and is seen as a remnant of the
primitive Saraswati river.
</item 38>

<item 39>
Karakum Desert
The desert is crossed by the second largest irrigation canal in the world, the Karakum Canal, which brings water from the Amu Darya to southern regions of the
desert. Construction on the canal was started in 1954 and completed in 1958. It is 1,375 km in length, and carries 13-20 km³ of water annually. Leakages from
the canal have created lakes and ponds along the canal and the rise in groundwater has caused widespread soil salination.
</item 39>

<item 40>
Shoalhaven Scheme
The Shoalhaven Scheme is a dual-purpose water supply and hydro-electric power generation scheme located on the South Coast region of New South Wales, Australia.
</item 40>

<item 41>
History of Saudi Arabia
For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers
in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist.
Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a
series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
</item 41>

<item 42>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 42>

<item 43>
Ur
Ur (Sumerian: Urim; Sumerian Cuneiform: 𒋀𒀕𒆠 URIM or 𒋀𒀊𒆠 URIM; Akkadian: Uru; Arabic: أور ‎ ‎) was an important Sumerian city - state in ancient Mesopotamia,
located at the site of modern Tell el - Muqayyar (Arabic: تل المقير ‎ ‎) in south Iraq's Dhi Qar Governorate. Although Ur was once a coastal city near the mouth
of the Euphrates on the Persian Gulf, the coastline has shifted and the city is now well inland, on the south bank of the Euphrates, 16 kilometres (9.9 mi) from
Nasiriyah in modern - day Iraq.
</item 43>

<item 44>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 44>

<item 45>
Water resources
Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are
distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total
human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas.
However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the
Persian Gulf.
</item 45>

<item 46>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 46>

<item 47>
Hevel Eilot Regional Council
Hevel Eilot Regional Council (, "Mo'atza Azorit Hevel Eilot") is a regional council in the Southern District of Israel, near the city of Eilat. It is the
southernmost regional council in Israel.
</item 47>

<item 48>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 48>

<item 49>
Shiraz
Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of
Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from
Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed
through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing
trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus
fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has
a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
</item 49>

<item 50>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 50>
=== END ITEM id=0b4643758625a2ac ===

=== ITEM id=dcae67728959a34b ===
Gold sentences and facts:
Sentence 0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana Mikael which not return for her third season.
  Fact 0.0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei.
  Fact 0.1: The Biggest Loser Brunei is the Bruneian version of the NBC reality television series The Biggest Loser.
  Fact 0.2: The season was called Lose It All because it is the biggest show of this Brunei series.
  Fact 0.3: The season was called Lose It All to prove to people that they should keep losing weight whether on the ranch or outside the ranch.
  Fact 0.4: The season premiered on March 13, 2012.
  Fact 0.5: The season introduced the new trainer Cristine Phoebe.
  Fact 0.6: Cristine Phoebe replaced Juliana Mikael, who did not return for her third season.
Sentence 1: The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984 after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the country's Ministry of Culture, Youth and Sports.
  Fact 1.0: The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei.
  Fact 1.1: The Embassy of the Philippines was opened in 1984, after Brunei gained independence from the United Kingdom.
  Fact 1.2: The Embassy of the Philippines is located in the Diplomatic Enclave of Bandar Seri Begawan.
  Fact 1.3: The Embassy of the Philippines is located behind the offices of the country's Ministry of Culture, Youth and Sports.
Sentence 2: Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines. It opens up to the Celebes Sea on the Pacific Ocean. General Santos City, one of the Philippines most important cities and ports, is located at the head of the bay, making the bay one of the busiest and often the sight of shipping accidents. The province of Sarangani, created in 1992, is named after the bay.
  Fact 2.0: Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines.
  Fact 2.1: Sarangani Bay opens up to the Celebes Sea on the Pacific Ocean.
  Fact 2.2: General Santos City, one of the Philippines' most important cities and ports, is located at the head of Sarangani Bay.
  Fact 2.3: Sarangani Bay is one of the busiest bays and is often the sight of shipping accidents, due to General Santos City.
  Fact 2.4: The province of Sarangani was created in 1992.
  Fact 2.5: The province of Sarangani is named after Sarangani Bay.
Sentence 3: General Santos, located on the shores of Sarangani Bay, is the most populous city in the region, but is governed independently from the province. The province of Sarangani used to be part of South Cotabato until it was made an independent province in 1992.
  Fact 3.0: General Santos is located on the shores of Sarangani Bay.
  Fact 3.1: General Santos is the most populous city in the region.
  Fact 3.2: General Santos is governed independently from the province of Sarangani.
  Fact 3.3: The province of Sarangani used to be part of South Cotabato.
  Fact 3.4: The province of Sarangani was made an independent province in 1992.

Retrieved items:
<item 1>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 1>

<item 2>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 2>

<item 3>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 3>

<item 4>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 4>

<item 5>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 5>

<item 6>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 6>

<item 7>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 7>

<item 8>
The Biggest Loser Brunei: Lose It All
The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television
series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight
weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana
Mikael which not return for her third season.
</item 8>

<item 9>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 9>

<item 10>
Ali Vincent
Alison "Ali" Vincent is the winner of the of the fitness reality television show "The Biggest Loser", which aired in early 2008. Vincent's in-competition weight
loss of 112 pounds earned her a $250,000 prize, and the first win by a female of a United States "The Biggest Loser" season. Vincent is to be featured as a
spokeswoman in print and television advertisements for fitness center chain 24 Hour Fitness, Biggest Loser ProteinG manufactured by Designer Whey and Infinity
Insurance.
</item 10>
=== END ITEM id=dcae67728959a34b ===
