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

This file has 6 items.

=== ITEM id=eb104ea94d3fd48f ===
Gold sentences and facts:
Sentence 0: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia. The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
  Fact 0.0: Belgrade, also known as Belgrade with Boris Malagurski, is a 2013 Serbian documentary film.
  Fact 0.1: The film Belgrade was directed by Boris Malagurski.
  Fact 0.2: The film Belgrade is about Belgrade, the capital of Serbia.
  Fact 0.3: The film Belgrade had its world premiere on 19 October 2013 at Sava Centar in Belgrade.
  Fact 0.4: The film Belgrade was aired on Radio Television Serbia on 20 October 2014.
Sentence 1: Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum 25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a decade after his death.
  Fact 1.0: Tito was interred in a mausoleum in Belgrade.
  Fact 1.1: The mausoleum forms part of a memorial complex in the grounds of the Museum of Yugoslav History.
  Fact 1.2: The Museum of Yugoslav History was formerly called 'Museum 25 May' and 'Museum of the Revolution'.
  Fact 1.3: The actual mausoleum is called House of Flowers (Kuća Cveća).
  Fact 1.4: Numerous people visit the House of Flowers as a shrine to 'better times'.
  Fact 1.5: The museum keeps the gifts Tito received during his presidency.
  Fact 1.6: The museum's collection also includes original prints of Los Caprichos by Francisco Goya, and many others.
  Fact 1.7: The Government of Serbia has planned to merge the Museum of Yugoslav History into the Museum of the History of Serbia.
  Fact 1.8: At the time of Tito's death, speculation began about whether his successors could continue to hold Yugoslavia together.
  Fact 1.9: Ethnic divisions and conflict grew after Tito's death.
  Fact 1.10: Ethnic divisions and conflict eventually erupted in a series of Yugoslav wars a decade after Tito's death.
Sentence 2: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 2.0: Media in Pristina have followed all elections held in Kosova.
  Fact 2.1: A great impact was noted in the Kosova local elections of 2013.
  Fact 2.2: Media dedicated most of their time in the Kosova local elections of 2013 to political debates, advertisements and political party programs.
Sentence 3: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 3.0: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 3.1: Serbian is the official language of Serbia.
  Fact 3.2: Serbian is co-official in the territory of Kosovo.
  Fact 3.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 3.4: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 3.5: Serbian is a recognized minority language in Croatia.
  Fact 3.6: Serbian is a recognized minority language in North Macedonia.
  Fact 3.7: Serbian is a recognized minority language in Romania.
  Fact 3.8: Serbian is a recognized minority language in Hungary.
  Fact 3.9: Serbian is a recognized minority language in Slovakia.
  Fact 3.10: Serbian is a recognized minority language in the Czech Republic.

Retrieved items:
<item 1>
Si mis campos hablaran
Si mis campos hablaran is a 1947 Chilean film directed by José Bohr and starring Chela Bon. It was entered into the 1954 Cannes Film Festival.
</item 1>

<item 2>
Languages of Italy
There are approximately 34 living spoken languages and related dialects in Italy, most of which are indigenous evolutions of Vulgar Latin, and thus are
classified as Romance languages. Although they are sometimes referred to as regional languages, there is no uniformity within any Italian region, and speakers
from one locale within a region are typically very aware of features that distinguish their local language from the speech of other places nearby. The official
and most widely spoken language is Italian, a descendant of Tuscan.
</item 2>

<item 3>
Miami
Miami is a major television production center, and the most important city in the U.S. for Spanish language media. Univisión, Telemundo and UniMÁS have their
headquarters in Miami, along with their production studios. The Telemundo Television Studios produces much of the original programming for Telemundo, such as
their telenovelas and talk shows. In 2011, 85% of Telemundo's original programming was filmed in Miami. Miami is also a major music recording center, with the
Sony Music Latin and Universal Music Latin Entertainment headquarters in the city, along with many other smaller record labels. The city also attracts many
artists for music video and film shootings.
</item 3>

<item 4>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 4>

<item 5>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 5>

<item 6>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 6>

<item 7>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 7>

<item 8>
Silence in Dreamland
Silence in Dreamland () is a 2013 Ecuador drama film directed by Tito Molina. It was selected as the Ecuadorian entry for the Best Foreign Language Film at the
87th Academy Awards, but was not nominated.
</item 8>

<item 9>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 9>

<item 10>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 10>
=== END ITEM id=eb104ea94d3fd48f ===

=== ITEM id=72a49b6418729f39 ===
Gold sentences and facts:
Sentence 0: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 0.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 0.1: Papa Roach was formed in 1993.
  Fact 0.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
Sentence 1: Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation). The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death metal label.
  Fact 1.0: Pathology is an American death metal band from San Diego, California.
  Fact 1.1: Pathology was formed in 2006 by drummer Dave Astor.
  Fact 1.2: Dave Astor was previously with The Locust and Cattle Decapitation.
  Fact 1.3: Pathology was signed to Victory Records for an over three-year period.
  Fact 1.4: Pathology is currently signed to Sevared Records.
  Fact 1.5: Sevared Records is an independent New York-based death metal label.
Sentence 2: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 2.0: The city of San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 2.1: The city of San Diego covers a land area of 372.1 square miles (963.7 km2).
  Fact 2.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 2.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 2.4: The urban area of San Diego is the third-largest urban area in the state, after the Los Angeles metropolitan area and the San Francisco metropolitan area.
  Fact 2.5: The Los Angeles and San Francisco metropolitan areas, along with the Riverside-San Bernardino area, form the California metropolitan areas larger than the San Diego metropolitan area.
  Fact 2.6: The San Diego metropolitan area had a total population of 3,095,313 at the 2010 census.
Sentence 3: "Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in 2005. A "clean" remix of the song called "Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix)" was featured in "Gran Turismo 4"; it was a bit faster, had the heavily distorted guitars toned down, and had a backing whisper of the words "getting away" instead of "..with murder".
  Fact 3.0: Getting Away with Murder is the first single from Papa Roach's third album, also titled Getting Away with Murder.
  Fact 3.1: The song shows the band's new sound.
  Fact 3.2: The sound of the song is hard rock instead of the band's previous nu metal sound.
  Fact 3.3: The song features no rapping at all.
  Fact 3.4: Rapping was used in Papa Roach's previous singles.
  Fact 3.5: The video for the song is performance-based and shows the band playing in a Stock Exchange Hall.
  Fact 3.6: The video for the song has references filled with fans, including sexual imagery.
  Fact 3.7: Lead singer Jacoby Shaddix described the video as stocks and bondage in an MTV2 interview.
  Fact 3.8: The video was directed by Motion Theory.
  Fact 3.9: The song is the former theme song for WWE Tough Enough.
  Fact 3.10: The song was featured in the 2004 video game (title omitted in source).
  Fact 3.11: The song was featured in the video game MX vs. ATV Unleashed in 2005.
  Fact 3.12: A clean remix of the song called Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix) was featured in Gran Turismo 4.
  Fact 3.13: The Gran Turismo 4 remix was a bit faster than the original.
  Fact 3.14: The Gran Turismo 4 remix had the heavily distorted guitars toned down.
  Fact 3.15: The Gran Turismo 4 remix had a backing whisper of the words getting away instead of ...with murder.

Retrieved items:
<item 1>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 1>

<item 2>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 2>

<item 3>
Getting Away with Murder (web series)
Getting Away with Murder is an American television and web series, which airs on the IFC in the United States.
</item 3>

<item 4>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 4>

<item 5>
Getting Away with Murder (song)
ATV Unleashed" in 2005. A "clean" remix of the song called "Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix)" was featured in "Gran Turismo 4"; it was a
bit faster, had the heavily distorted guitars toned down, and had a backing whisper of the words "getting away" instead of "..with murder".
</item 5>

<item 6>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 6>

<item 7>
Getting Away with Murder (song)
"Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the
sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's
previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery
which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song
is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in
2005.
</item 7>

<item 8>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 8>

<item 9>
Pathology (band)
Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation).
The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death
metal label.
</item 9>

<item 10>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 10>
=== END ITEM id=72a49b6418729f39 ===

=== ITEM id=59025e843b1a7f17 ===
Gold sentences and facts:
Sentence 0: Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
  Fact 0.0: Another common measurement of personal income is the mean household income.
  Fact 0.1: Unlike the median household income, which divides all households in two halves, the mean income is the average income earned by American households.
  Fact 0.2: For mean income, the income of all households is divided by the number of all households.
  Fact 0.3: The mean income is usually more affected by the relatively unequal distribution of income, which tilts towards the top.
  Fact 0.4: As a result, the mean tends to be higher than the median income.
  Fact 0.5: The top earning households boost the mean income.
  Fact 0.6: According to the US Census Bureau 2014 Annual Social and Economic Supplement, the mean household income in the United States was $72,641.
Sentence 1: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and was later syndicated to cable television for rebroadcast.
  Fact 1.0: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film.
  Fact 1.1: The Wild Women of Chastity Gulch was directed by Philip Leacock.
  Fact 1.2: The Wild Women of Chastity Gulch stars Priscilla Barnes.
  Fact 1.3: The Wild Women of Chastity Gulch stars Lee Horsley.
  Fact 1.4: The Wild Women of Chastity Gulch stars Joan Collins.
  Fact 1.5: The Wild Women of Chastity Gulch stars Donny Osmond.
  Fact 1.6: The Wild Women of Chastity Gulch stars Morgan Brittany.
  Fact 1.7: The Wild Women of Chastity Gulch stars Lisa Whelchel.
  Fact 1.8: The Wild Women of Chastity Gulch was executive produced by Aaron Spelling.
  Fact 1.9: The Wild Women of Chastity Gulch premiered on ABC on October 31, 1982.
  Fact 1.10: The Wild Women of Chastity Gulch was later syndicated to cable television for rebroadcast.
Sentence 2: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 2.0: Aaron Spelling was born on April 22, 1923.
  Fact 2.1: Aaron Spelling died on June 23, 2006.
  Fact 2.2: Aaron Spelling was an American film and television producer.
  Fact 2.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 2.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 2.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 2.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 2.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 2.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 2.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 2.10: Aaron Spelling served as producer of Mod Squad (1968-1973).
  Fact 2.11: Aaron Spelling served as producer of The Rookies (1972-1976).
  Fact 2.12: Aaron Spelling served as producer of Sunset Beach (1997-1999).

Retrieved items:
<item 1>
Wild Women
Wild Women is a 1918 American comedy western film directed by John Ford and featuring Harry Carey. The film is considered to be lost.
</item 1>

<item 2>
The Lord of the G-Strings: The Femaleship of the String
The Lord of the G-Strings: The Femaleship of the String is a 2003 American made for cable erotic film written and directed by Terry M. West. It is based on the
novel "The Lord of the Rings" by J. R. R. Tolkien.
</item 2>

<item 3>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 3>

<item 4>
Philadelphia
According to the Census Bureau, the median household income in 2013 was $36,836, down 7.9 percent from 2008 when the median household income was $40,008 (in
2013 dollars). For comparison, the median household income among metropolitan areas was $60,482, down 8.2 percent in the same period, and the national median
household income was $55,250, down 7.0 percent from 2008. The city's wealth disparity is evident when neighborhoods are compared. Residents in Society Hill had
a median household income of $93,720 while residents in one of North Philadelphia's districts reported the lowest median household income, $14,185.
</item 4>

<item 5>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 5>

<item 6>
Economy of the United States
The nation's economy is fueled by abundant natural resources, a well - developed infrastructure, and high productivity. It has the second - highest total -
estimated value of natural resources, valued at $45 trillion in 2016. Americans have the highest average household and employee income among OECD nations, and
in 2010, they had the fourth - highest median household income, down from second - highest in 2007. The United States has held the world's largest national
economy (not including colonial empires) since at least the 1890s. It is the world's third - largest producer of oil and natural gas. In 2016, it was the
world's largest trading nation as well as its second - largest manufacturer, representing a fifth of the global manufacturing output. The U.S. also has both the
largest economy and the largest industrial sector, at 2005 prices according to the UNCTAD. The U.S. not only has the largest internal market for goods, but also
dominates the trade in services. U.S. total trade amounted to $4.92 trillion in 2016. Of the world's 500 largest companies, 134 are headquartered in the US.
</item 6>

<item 7>
Household income in the United States
Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the
mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all
households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends
to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US
Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
</item 7>

<item 8>
Household income in the United States
One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the
Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
</item 8>

<item 9>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 9>

<item 10>
The Goddess of Sagebrush Gulch
The Goddess of Sagebrush Gulch is a 1912 American short silent Western film directed by D. W. Griffith and starring Blanche Sweet.
</item 10>
=== END ITEM id=59025e843b1a7f17 ===

=== ITEM id=2d6e6b7ce643a1f4 ===
Gold sentences and facts:
Sentence 0: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 0.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 0.1: The dynasty defeated Siam in 1614.
  Fact 0.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 0.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 0.4: The Restored Toungoo kings created a legal and political framework.
  Fact 0.5: The basic features of that legal and political framework would continue well into the 19th century.
  Fact 0.6: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 0.7: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 0.8: The Restored Toungoo kingdom's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 0.9: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 0.10: From the 1720s onward, the kingdom faced a nagging rebellion in Lan Na.
  Fact 0.11: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 0.12: Hanthawaddy forces sacked Ava in 1752.
  Fact 0.13: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 1: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 1.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 1.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 1.2: The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 1.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 1.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean.
  Fact 1.5: The Ajuran Empire employed a new coinage which followed the Ottoman pattern.
  Fact 1.6: The Ajuran coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar is also known as Burma.
  Fact 2.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 2.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.4: Myanmar lies to the southeast of the Himalayas.
  Fact 2.5: Myanmar has the Bay of Bengal to its west.
  Fact 2.6: Myanmar has the Andaman Sea to its south.
  Fact 2.7: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
  Fact 3.0: Tham Non is a cave to the north of Vang Vieng, Laos.
  Fact 3.1: Tham Non is located in close proximity to the Nam Song River.

Retrieved items:
<item 1>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 1>

<item 2>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 2>

<item 3>
Somalis
Growing out of the Somali people's rich storytelling tradition, the first few feature-length Somali films and cinematic festivals emerged in the early 1960s,
immediately after independence. Following the creation of the Somali Film Agency (SFA) regulatory body in 1975, the local film scene began to expand rapidly.
The Somali filmmaker Ali Said Hassan concurrently served as the SFA's representative in Rome. In the 1970s and early 1980s, popular musicals known as riwaayado
were the main driving force behind the Somali movie industry. Epic and period films as well as international co-productions followed suit, facilitated by the
proliferation of video technology and national television networks. Said Salah Ahmed during this period directed his first feature film, The Somali Darwish (The
Somalia Dervishes), devoted to the Dervish State. In the 1990s and 2000s, a new wave of more entertainment-oriented movies emerged. Referred to as Somaliwood,
this upstart, youth-based cinematic movement has energized the Somali film industry and in the process introduced innovative storylines, marketing strategies
and production techniques.
</item 3>

<item 4>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 4>

<item 5>
Myanmar
The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper
Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well
into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly
reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s
onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the
Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
</item 5>

<item 6>
Rebellion of the Alpujarras (1499–1501)
The Rebellion of the Alpujarras (1499–1501) was a series of uprisings by the Muslim population of the Kingdom of Granada, Crown of Castile (formerly, the
Emirate of Granada) against their Catholic rulers. They began in 1499 in the city of Granada in response to mass forced conversion of the Muslim population to
the Catholic faith, which were perceived as violations of the 1491 Treaty of Granada. The uprising in the city quickly died down, but it was followed by more
serious revolts in the nearby mountainous area of the Alpujarras. The Catholic forces, on some occasions led personally by King Ferdinand, succeeded in
suppressing the revolts and inflicted severe punishment on the Muslim population.
</item 6>

<item 7>
Somali Latin alphabet
The Somali Latin alphabet is an official writing script in the Federal Republic of Somalia and its constituent Federal Member States. It was developed by the
Somali linguist Shire Jama Ahmed specifically for transcribing the Somali language, and is based on the Latin script. The Somali Latin alphabet uses all letters
of the English Latin alphabet except "p", "v" and "z". There are no diacritics or other special characters, although it includes three consonant digraphs: DH,
KH and SH. Tone is not marked and a word-initial glottal stop is also not shown. Capital letters are used for names and at the beginning of a sentence.
</item 7>

<item 8>
Mexican War of Independence
On September 27, 1821 the Army of the Three Guarantees entered Mexico City, and the following day Iturbide proclaimed the independence of the Mexican Empire, as
New Spain was henceforth to be called. The Treaty of Córdoba was not ratified by the Spanish Cortes. Iturbide included a special clause in the treaty that left
open the possibility for a criollo monarch to be appointed by a Mexican congress if no suitable member of the European royalty would accept the Mexican crown.
Half of the new government employees appointed were Iturbide's followers.
</item 8>

<item 9>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 9>

<item 10>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 10>

<item 11>
Siddhi Savetsila
Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal
grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V
(Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a
direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
</item 11>

<item 12>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 12>

<item 13>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 13>

<item 14>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 14>

<item 15>
Somalis
Somali dialects are divided into three main groups: Northern, Benaadir and Maay. Northern Somali (or Northern-Central Somali) forms the basis for Standard
Somali. Benaadir (also known as Coastal Somali) is spoken on the Benadir coast from Adale to south of Merca, including Mogadishu, as well as in the immediate
hinterland. The coastal dialects have additional phonemes which do not exist in Standard Somali. Maay is principally spoken by the Digil and Mirifle (Rahanweyn)
clans in the southern areas of Somalia.
</item 15>

<item 16>
Texas Declaration of Independence
Texas Declaration of Independence 1836 facsimile of the Texas Declaration of Independence Created March 2, 1836 Ratified March 3, 1836 Location Engrossed copy:
Texas State Library and Archives Commission Signatories 60 delegates to the Consultation Purpose To announce and explain separation from Mexico
</item 16>

<item 17>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 17>

<item 18>
Communications in Somalia
The Somali Postal Service (Somali Post) is the national postal service of the Federal Government of Somalia. It is part of the Ministry of Information, Posts
and Telecommunication.
</item 18>

<item 19>
History of South Sudan
The lack of formal authority was filled in the 1850s by a set of powerful merchant princes. In the east Muhammad Ahmad al-Aqqad controlled much land, but the
most powerful was Al-Zubayr Rahma Mansur who came to control the Bahr el Ghazal and other parts of South Sudan. Al-Zubayr was a merchant from Khartoum, who
hired his own private army and marched south.
</item 19>

<item 20>
American Revolutionary War
Date April 19, 1775 -- September 3, 1783 (8 years, 4 months and 15 days) Ratification effective: May 12, 1784 (9 years and 23 days) Location Eastern North
America, Caribbean Sea, Indian subcontinent, Africa, the Atlantic Ocean, and the Indian Ocean Result Allied victory: Peace of Paris British recognition of
American independence End of the First British Empire British retention of Canada and Gibraltar Territorial changes Great Britain cedes to the United States the
area east of the Mississippi River and south of the Great Lakes and St. Lawrence River Great Britain cedes East Florida, West Florida, and Menorca to Spain
Great Britain cedes Tobago and Senegal to France Dutch Republic cedes Negapatnam to Great Britain
</item 20>

<item 21>
Patani United Liberation Organisation
The Patani United Liberation Organisation (Malay: Pertubuhan Pembebasan Bersatu Patani; abbreviated PULO) is a separatist insurgent group in Thailand, calling
for an independent Patani. The PULO, along with others, is currently fighting for the independence of Thailand's predominantly Malay Muslim south.
</item 21>

<item 22>
Somalis
In 1975, the most prominent government reforms regarding family law in a Muslim country were set in motion in the Somali Democratic Republic, which put women
and men, including husbands and wives, on complete equal footing. The 1975 Somali Family Law gave men and women equal division of property between the husband
and wife upon divorce and the exclusive right to control by each spouse over his or her personal property.
</item 22>

<item 23>
Myanmar
The Burmese regime has attempted to forcibly expel Rohingya and bring in non-Rohingyas to replace them—this policy has resulted in the expulsion of
approximately half of the 800,000 Rohingya from Burma, while the Rohingya people have been described as "among the world's least wanted" and "one of the world's
most persecuted minorities." But the origin of ‘most persecuted minority’ statement is unclear.
</item 23>

<item 24>
Somalia at the 2008 Summer Olympics
Somalia sent a delegation to compete at the 2008 Summer Olympics in Beijing, China. The country's participation at Beijing marked its seventh in the Summer
Olympics since its debut in 1972 Games. The delegation included two track and field athletes: sprinter Samiya Yuusf Omar and long-distance runner Abdinasir Said
Ibrahim. Neither athlete progressed past the first round of their respective competitions. Omar's story, having trained in Mogadishu during the Somali Civil
War, was covered by the media at the time, and later featured in a graphic novel following her death.
</item 24>

<item 25>
Communications in Somalia
The Mogadishu-based Somali National Television is the principal national public service broadcaster. On March 18, 2011, the Ministry of Information of the
Transitional Federal Government began experimental broadcasts of the new TV channel. After a 20-year hiatus, the station was shortly thereafter officially
re-launched on April 4, 2011. SNTV broadcasts 24 hours a day, and can be viewed both within Somalia and abroad via terrestrial and satellite platforms.
</item 25>

<item 26>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 26>

<item 27>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 27>

<item 28>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 28>

<item 29>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 29>

<item 30>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 30>

<item 31>
Umayyad Caliphate
Many Muslims criticized the Umayyads for having too many non-Muslim, former Roman administrators in their government. St John of Damascus was also a high
administrator in the Umayyad administration. As the Muslims took over cities, they left the peoples political representatives and the Roman tax collectors and
the administrators. The taxes to the central government were calculated and negotiated by the peoples political representatives. The Central government got paid
for the services it provided and the local government got the money for the services it provided. Many Christian cities also used some of the taxes on maintain
their churches and run their own organizations. Later the Umayyads were criticized by some Muslims for not reducing the taxes of the people who converted to
Islam. These new converts continues to pay the same taxes that were previously negotiated.
</item 31>

<item 32>
Communications in Somalia
On 1 November 2013, international postal services for Somalia officially resumed. The Universal Postal Union is now assisting the Somali Postal Service to
develop its capacity, including providing technical assistance and basic mail processing equipment.
</item 32>

<item 33>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 33>

<item 34>
Mali
In January 2012, an armed conflict broke out in northern Mali, which Tuareg rebels took control of by April and declared the secession of a new state, Azawad.
The conflict was complicated by a military coup that took place in March and later fighting between Tuareg and Islamist rebels. In response to Islamist
territorial gains, the French military launched Opération Serval in January 2013. A month later, Malian and French forces recaptured most of the north.
Presidential elections were held on 28 July 2013, with a second round run-off held on 11 August, and legislative elections were held on 24 November and 15
December 2013.
</item 34>

<item 35>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 35>

<item 36>
Umayyad Caliphate
The Hashimiyya movement (a sub-sect of the Kaysanites Shia), led by the Abbasid family, overthrew the Umayyad caliphate. The Abbasids were members of the Hashim
clan, rivals of the Umayyads, but the word "Hashimiyya" seems to refer specifically to Abu Hashim, a grandson of Ali and son of Muhammad ibn al-Hanafiyya.
According to certain traditions, Abu Hashim died in 717 in Humeima in the house of Muhammad ibn Ali, the head of the Abbasid family, and before dying named
Muhammad ibn Ali as his successor. This tradition allowed the Abbasids to rally the supporters of the failed revolt of Mukhtar, who had represented themselves
as the supporters of Muhammad ibn al-Hanafiyya.
</item 36>

<item 37>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 37>

<item 38>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 38>

<item 39>
Somalis
A number of writing systems have been used over the years for transcribing the language. Of these, the Somali alphabet is the most widely used, and has been the
official writing script in Somalia since the government of former President of Somalia Mohamed Siad Barre formally introduced it in October 1972. The script was
developed by the Somali linguist Shire Jama Ahmed specifically for the Somali language, and uses all letters of the English Latin alphabet except p, v and z.
Besides Ahmed's Latin script, other orthographies that have been used for centuries for writing Somali include the long-established Arabic script and Wadaad's
writing. Indigenous writing systems developed in the twentieth century include the Osmanya, Borama and Kaddare scripts, which were invented by Osman Yusuf
Kenadid, Abdurahman Sheikh Nuur and Hussein Sheikh Ahmed Kaddare, respectively.
</item 39>

<item 40>
Somalis
The young directors Abdisalam Aato of Olol Films and Abdi Malik Isak are at the forefront of this quiet revolution.
</item 40>

<item 41>
Mint (facility)
At about the same time, coins and mints appeared independently in China and spread to Korea and Japan. The manufacture of coins in the Roman Empire, dating from
about the 4th century BC, significantly influenced later development of coin minting in Europe.
</item 41>

<item 42>
Mali
Although Mali has enjoyed a reasonably good inter-ethnic relationships based on the long history of coexistence, some hereditary servitude and bondage
relationship exist, as well as ethnic tension between settled Songhai and nomadic Tuaregs of the north. Due to a backlash against the northern population after
independence, Mali is now in a situation where both groups complain about discrimination on the part of the other group. This conflict also plays a role in the
continuing Northern Mali conflict where there is a tension between both Tuaregs and the Malian government, and the Tuaregs and radical Islamists who are trying
to establish sharia law.
</item 42>

<item 43>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 43>

<item 44>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 44>

<item 45>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 45>

<item 46>
Somalis
Somalis (Somali: Soomaali, Arabic: صومال‎) are an ethnic group inhabiting the Horn of Africa (Somali Peninsula). The overwhelming majority of Somalis speak the
Somali language, which is part of the Cushitic branch of the Afro-Asiatic family. They are predominantly Sunni Muslim. Ethnic Somalis number around 16-20
million and are principally concentrated in Somalia (around 12.3 million), Ethiopia (4.6 million), Kenya (2.4 million), and Djibouti (464,600), with many also
residing in parts of the Middle East, North America and Europe.
</item 46>

<item 47>
First Anglo-Burmese War
Fifteen thousand European and Indian soldiers died, together with an unknown number of Burmese military and civilian casualties. The high cost of the campaign
to the British, 5–13 million pounds sterling (£413 million – £1.07 billion as of 2018), contributed to a severe economic crisis in British India which cost the
East India Company its remaining privileges.For the Burmese Empire, it was the beginning of the end of their independence. The Third Burmese Empire, for a brief
time the terror of British India, was crippled and no longer a threat to the eastern frontier of British India. The Burmese would be crushed for years to come
by repaying the heavy indemnity of one million pounds (then US$5 million), a large sum at that time. The British would wage two more wars against a
much-weakened Burma, and swallow up the entire country by 1885.
</item 47>

<item 48>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 48>

<item 49>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 49>

<item 50>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 50>
=== END ITEM id=2d6e6b7ce643a1f4 ===

=== ITEM id=789155143d7c8e37 ===
Gold sentences and facts:
Sentence 0: WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated Shirley in the Town of Glenmore in southeastern Brown County.
  Fact 0.0: WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin.
  Fact 0.1: WAPL serves the Green Bay and Appleton-Oshkosh areas.
  Fact 0.2: WAPL is owned by Woodward Communications.
  Fact 0.3: WAPL has studios on College Avenue in Appleton.
  Fact 0.4: WAPL's transmitting facilities are located near the WGBA Tower west of unincorporated Shirley in the Town of Glenmore.
  Fact 0.5: WAPL's transmitting facilities are in southeastern Brown County.
Sentence 1: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 1.0: John C. Petersen was born on November 2, 1842 and died on July 10, 1887.
  Fact 1.1: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 1.2: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 1.3: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 1.4: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 1.5: John C. Petersen was opposed by a Democrat in his re-election.
Sentence 2: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 2.0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin.
  Fact 2.1: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 2.2: Pulaski High School serves students in grades 9 through 12.
  Fact 2.3: The mascot of Pulaski High School is the Red Raider.
Sentence 3: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 3.0: Quinn was born in Green Bay, Wisconsin.
  Fact 3.1: Quinn was a realtor.
  Fact 3.2: Quinn served on the Green Bay Common Council.
  Fact 3.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 3.4: Quinn served on the local Board of Education.
  Fact 3.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 3.6: Quinn was a Republican.

Retrieved items:
<item 1>
KAPE
KAPE (1550 AM, "Cape Radio 1550") is an American radio station licensed to serve the community of Cape Girardeau, Missouri. The station is owned by Withers
Broadcasting and the broadcast license is held by Withers Broadcasting Company of Missouri, LLC.
</item 1>

<item 2>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 2>

<item 3>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 3>

<item 4>
WNAM
WNAM (1280 AM) is an adult standards formatted radio station licensed to Neenah-Menasha, Wisconsin, that serves the Appleton-Oshkosh area. The station is owned
by Cumulus Media. It uses the "America's Best Music" format supplied by co-owned Westwood One, that combines soft oldies and soft adult contemporary music with
a few standards songs each hour.
</item 4>

<item 5>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 5>

<item 6>
WUSH
WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair
Telecable, Inc.
</item 6>

<item 7>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 7>

<item 8>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 8>

<item 9>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 9>

<item 10>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 10>
=== END ITEM id=789155143d7c8e37 ===

=== ITEM id=0fb644f92d7be667 ===
Gold sentences and facts:
Sentence 0: The Dukes of Hazzard follows the adventures of ``The Duke Boys, ''cousins Bo Duke (John Schneider) and Luke Duke (Tom Wopat) (including Coy and Vance Duke for most of season 5), who live on a family farm in fictional Hazzard County, Georgia, with their attractive female cousin Daisy (Catherine Bach) and their wise old Uncle Jesse (Denver Pyle). The Duke boys race around in their customized 1969 Dodge Charger stock car, dubbed (The) General Lee, evading crooked and corrupt county commissioner Boss Hogg (Sorrell Booke) and his bumbling and corrupt Sheriff Rosco P. Coltrane (James Best) along with his deputy (s), and always managing to get caught in the middle of the various escapades and incidents that often occur in the area. Bo and Luke had previously been sentenced to probation for illegal transportation of moonshine; their Uncle Jesse made a plea bargain with the U.S. Government to refrain from distilling moonshine in exchange for Bo and Luke's freedom. As a result, Bo and Luke are on probation and not allowed to carry firearms -- instead, they often use compound bows, sometimes with arrows tipped with dynamite -- or to leave Hazzard County unless they get probation permission from their probation officer, Boss Hogg, although the exact details of their probation terms vary from episode to episode. Sometimes it is implied that they would be jailed for merely crossing the county line; on other occasions, it is shown that they may leave Hazzard, as long as they are back within a certain time limit. Several other technicalities of their probation also came into play at various times.
  Fact 0.0: The Dukes of Hazzard follows the adventures of the Duke Boys.
  Fact 0.1: Bo Duke is a cousin of Luke Duke.
  Fact 0.2: Bo Duke is played by John Schneider.
  Fact 0.3: Luke Duke is played by Tom Wopat.
  Fact 0.4: Coy and Vance Duke are cousins who appear for most of season 5.
  Fact 0.5: Bo Duke and Luke Duke live on a family farm in fictional Hazzard County, Georgia.
  Fact 0.6: Daisy Duke is their attractive female cousin.
  Fact 0.7: Daisy Duke is played by Catherine Bach.
  Fact 0.8: Uncle Jesse is their wise old uncle.
  Fact 0.9: Uncle Jesse is played by Denver Pyle.
  Fact 0.10: The Duke boys race around in a customized 1969 Dodge Charger stock car called The General Lee.
  Fact 0.11: Boss Hogg is a crooked and corrupt county commissioner played by Sorrell Booke.
  Fact 0.12: Sheriff Rosco P. Coltrane is a bumbling and corrupt sheriff played by James Best.
  Fact 0.13: Sheriff Rosco P. Coltrane works with his deputy or deputies.
  Fact 0.14: The Duke boys evade Boss Hogg and Sheriff Rosco P. Coltrane.
  Fact 0.15: The Duke boys often get caught in the middle of various escapades and incidents that occur in the area.
Sentence 1: State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind ''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude 80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.) Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m) Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue (R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
  Fact 1.0: Bo and Luke had previously been sentenced to probation for illegal transportation of moonshine.
  Fact 1.1: Their Uncle Jesse made a plea bargain with the U.S. Government.
  Fact 1.2: Under the plea bargain, Uncle Jesse agreed to refrain from distilling moonshine.
  Fact 1.3: In exchange for the plea bargain, Bo and Luke were freed.
  Fact 1.4: Bo and Luke are on probation.
  Fact 1.5: Bo and Luke are not allowed to carry firearms.
  Fact 1.6: Bo and Luke often use compound bows instead of firearms.
  Fact 1.7: Bo and Luke sometimes use arrows tipped with dynamite.
  Fact 1.8: Bo and Luke are not allowed to leave Hazzard County unless they get probation permission from their probation officer.
  Fact 1.9: Boss Hogg is their probation officer.
  Fact 1.10: The exact details of their probation terms vary from episode to episode.
  Fact 1.11: Sometimes it is implied that Bo and Luke would be jailed for merely crossing the county line.
  Fact 1.12: On other occasions, it is shown that Bo and Luke may leave Hazzard as long as they are back within a certain time limit.
  Fact 1.13: Several other technicalities of their probation also came into play at various times.

Retrieved items:
<item 1>
The Dukes of Hazzard
The Dukes of Hazzard: Hazzard in Hollywood The Dukes of Hazzard (film) The Dukes of Hazzard: The Beginning Related shows Moonrunners (movie) Enos External links
Website www.warnervideo.com/dukesofhazzarddvd/
</item 1>

<item 2>
Luke Duke
Lucas K. ``Luke ''Duke was born on November 6, 1951, Luke is a fictional character in the American television series The Dukes of Hazzard which ran from 1979 to
1985. Luke was played by Tom Wopat.
</item 2>

<item 3>
The Dukes of Hazzard
The Dukes of Hazzard follows the adventures of ``The Duke Boys, ''cousins Bo Duke (John Schneider) and Luke Duke (Tom Wopat) (including Coy and Vance Duke for
most of season 5), who live on a family farm in fictional Hazzard County, Georgia, with their attractive female cousin Daisy (Catherine Bach) and their wise old
Uncle Jesse (Denver Pyle). The Duke boys race around in their customized 1969 Dodge Charger stock car, dubbed (The) General Lee, evading crooked and corrupt
county commissioner Boss Hogg (Sorrell Booke) and his bumbling and corrupt Sheriff Rosco P. Coltrane (James Best) along with his deputy (s), and always managing
to get caught in the middle of the various escapades and incidents that often occur in the area. Bo and Luke had previously been sentenced to probation for
illegal transportation of moonshine; their Uncle Jesse made a plea bargain with the U.S. Government to refrain from distilling moonshine in exchange for Bo and
Luke's freedom.
</item 3>

<item 4>
Georgia (U.S. state)
State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind
''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan
area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude
80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.)
</item 4>

<item 5>
The Dukes of Hazzard
The Dukes of Hazzard is an American action - comedy television series that aired on CBS from January 26, 1979, to February 8, 1985. The show aired for a total
of 147 episodes spanning seven seasons. The series was inspired by the 1975 film Moonrunners, which was also created by Gy Waldron and had many identical or
similar character names and concepts.
</item 5>

<item 6>
The Dukes of Hazzard (film)
After retrieving the General Lee before Rosco can, the Dukes go to Atlanta to visit a local university geology lab, meeting up with Katie - Lynn Johnson (Nikki
Griffin), a Hazzard county girl and the Dukes' love interest, and her Australian roommate Annette (Jacqui Maxwell). At the lab, they discover Boss Hogg's
intentions of turning the county into a strip coalmine. They are later arrested by Atlanta Police after running from campus police. Back in Hazzard, Daisy
learns, with the help of Sheriff Deputy Enos Strate (Michael Weston), that Billy Prickett has been hired by Boss Hogg to participate in the Rally as a ringer.
Boss Hogg then heads to Atlanta where he informs the Duke boys, in lock - up, that they are too late to stop him and reveals that the vote on Hogg's proposition
is at the same time as the rally, explaining Billy Prickett's involvement. During a transfer from detainment, Daisy helps the boys escape from the patrol car
and they speed home to try to inform the townsfolk, escaping Atlanta Police, and the Georgia State Patrol after Bo out - maneuvers the city cops.
</item 6>

<item 7>
The Dukes of Hazzard
The Dukes of Hazzard Genre Action / Adventure Family Comedy - drama Created by Gy Waldron and Jerry Rushing Starring Tom Wopat John Schneider Catherine Bach
Denver Pyle Rick Hurst Sonny Shroyer Ben Jones James Best Sorrell Booke Waylon Jennings Byron Cherry Christopher Mayer Narrated by Waylon Jennings Opening theme
``Good Ol 'Boys ''performed by Waylon Jennings Country of origin United States Original language (s) English No. of seasons 7 No. of episodes 147 (list of
episodes) Production Camera setup Single - camera Running time 45 -- 49 minutes Production company (s) Paul R. Picard Productions and Piggy Productions, Inc.
(season 1) Lou Step Productions (seasons 2 -- 7) Warner Bros. Television Distributor Warner Bros. Television Distribution Release Original network CBS Audio
format Mono Original release January 26, 1979 (1979 - 01 - 26) -- February 8, 1985 (1985 - 02 - 08) Chronology Followed by The Dukes The Dukes of Hazzard:
Reunion!
</item 7>

<item 8>
Georgia (U.S. state)
Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m)
Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor
Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue
(R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
</item 8>

<item 9>
The Dukes of Hazzard (film)
Cousins Bo (Seann William Scott), Luke (Johnny Knoxville), and Daisy Duke (Jessica Simpson) run a moonshine business for their Uncle Jesse (Willie Nelson) in
Hazzard County, Georgia. The cousins' primary mode of transportation is an orange 1969 Dodge Charger that the boys affectionately refer to as the ``General Lee
''. Along the way, the family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg, widely known as`` Boss Hogg'' (Burt Reynolds), and his
willing but dimwitted henchman, Sheriff Rosco P. Coltrane (M.C. Gainey).
</item 9>

<item 10>
The Dukes of Hazzard
Government to refrain from distilling moonshine in exchange for Bo and Luke's freedom. As a result, Bo and Luke are on probation and not allowed to carry
firearms -- instead, they often use compound bows, sometimes with arrows tipped with dynamite -- or to leave Hazzard County unless they get probation permission
from their probation officer, Boss Hogg, although the exact details of their probation terms vary from episode to episode. Sometimes it is implied that they
would be jailed for merely crossing the county line; on other occasions, it is shown that they may leave Hazzard, as long as they are back within a certain time
limit. Several other technicalities of their probation also came into play at various times.
</item 10>
=== END ITEM id=0fb644f92d7be667 ===
