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

=== ITEM id=5ffed58470fecb77 ===
Gold sentences and facts:
Sentence 0: In 1166 Stefan Nemanja overthrew Tihomir in a coup and had him and his brothers, Stracimir and Miroslav, expelled to Byzantium in 1167/1168. Stefan Nemanja defeated Tihomir and his Byzantine army. Tihomir drowned in a river and the other brothers were stripped of their titles, with Nemanja becoming ruler of All Serbia. He pardoned his brothers and Stracimir continued to rule his lands. When Stefan Nemanja besieged and retook control of Duklja in the 1180s, Stracimir and Miroslav attacked the forces of Doclean ruler and kinsman Mihailo.
  Fact 0.0: In 1166, Stefan Nemanja overthrew Tihomir in a coup.
  Fact 0.1: Stefan Nemanja had Tihomir and Tihomir's brothers, Stracimir and Miroslav, expelled to Byzantium in 1167/1168.
  Fact 0.2: Stefan Nemanja defeated Tihomir and Tihomir's Byzantine army.
  Fact 0.3: Tihomir drowned in a river.
  Fact 0.4: The other brothers of Tihomir were stripped of their titles.
  Fact 0.5: Stefan Nemanja became ruler of All Serbia.
  Fact 0.6: Stefan Nemanja pardoned the brothers of Tihomir.
  Fact 0.7: Stracimir continued to rule Stracimir's own lands.
  Fact 0.8: When Stefan Nemanja besieged and retook control of Duklja in the 1180s, Stracimir and Miroslav attacked the forces of Doclean ruler and kinsman Mihailo.
Sentence 1: He is widely considered as one of the most important figures of Serbian history. Saint Sava is venerated by the Serbian Orthodox Church as its founder on . Many artistic works from the Middle Ages to modern times have interpreted his career. He is the patron saint of Serbia, Serbs, and Serbian education. The Church of Saint Sava in Belgrade is dedicated to him, built where the Ottomans burnt his remains in 1594 during an uprising in which the Serbs used icons of Sava as their war flags; the church is one of the largest church buildings in the world.
  Fact 1.0: Saint Sava is widely considered one of the most important figures of Serbian history.
  Fact 1.1: Saint Sava is venerated by the Serbian Orthodox Church as its founder.
  Fact 1.2: Many artistic works from the Middle Ages to modern times have interpreted Saint Sava's career.
  Fact 1.3: Saint Sava is the patron saint of Serbia, Serbs, and Serbian education.
  Fact 1.4: The Church of Saint Sava in Belgrade is dedicated to Saint Sava.
  Fact 1.5: The Church of Saint Sava in Belgrade was built where the Ottomans burnt Saint Sava's remains in 1594.
  Fact 1.6: The Ottomans burnt Saint Sava's remains during an uprising in which the Serbs used icons of Sava as their war flags.
  Fact 1.7: The Church of Saint Sava is one of the largest church buildings in the world.

Retrieved items:
<item 1>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 1>

<item 2>
Dimitar Zograf
Born in Samokov to the family of Hristo Dimitrov, the founder of the Samokov iconographic school, Dimitar was the elder brother of the better-known painter
Zahari Zograf. Dimitar was taught iconography by his father in his workshop and by his father's death in 1819 he was already an accomplished painter, taking the
leadership of his father's workshop and often working for the same monasteries and architects as his father.
</item 2>

<item 3>
Vladimir Karalić
Vladimir Karalić (, born 22 March 1984 in Belgrade) is a Bosnian-Herzegovinian professional footballer who currently plays for First League of the Republika
Srpska club Sloboda Mrkonjić Grad as a forward.
</item 3>

<item 4>
Svatopluk II
Svatopluk II or Svätopluk II (Latin: "Zentobolchus") was a member of the House of Mojmír and Prince in Moravia (maybe of Nitra) from 894 to 899, as which he
strove to control all of Great Moravia.
</item 4>

<item 5>
Tsibritsa
The Tsibritsa (, pronounced ; also transliterated as "Cibrica", "Tzibritza"; ) is a river in the western Danubian Plain of northern Bulgaria and a right
tributary of the Danube. The river originates in the Shiroka Planina ("Wide Mountain") area of the Fore-Balkan Mountains near the Serbian border and flows in a
northeast direction diagonally through Montana Province. East of the village of Dolni Tsibar in Valchedram municipality, it flows into the Danube.
</item 5>

<item 6>
Saint Sava
He is widely considered as one of the most important figures of Serbian history. Saint Sava is venerated by the Serbian Orthodox Church as its founder on . Many
artistic works from the Middle Ages to modern times have interpreted his career. He is the patron saint of Serbia, Serbs, and Serbian education. The Church of
Saint Sava in Belgrade is dedicated to him, built where the Ottomans burnt his remains in 1594 during an uprising in which the Serbs used icons of Sava as their
war flags; the church is one of the largest church buildings in the world.
</item 6>

<item 7>
Bojana Stamenov
Bojana Stamenov (; born 24 June 1986) is a Serbian singer and musician best known for performing soul, jazz and R&B music, who represented Serbia, placing 9th
in the Eurovision Song Contest 2015 with the song "Beauty Never Lies". She also participates in performances for children in the Boško Buha Theatre in Belgrade.
Stamenov had her first concert on 13 June, in Sava Centar in Belgrade, while working on her debut album. The singer has announced that all the records will be
in English.
</item 7>

<item 8>
Stracimir Zavidović
In 1166 Stefan Nemanja overthrew Tihomir in a coup and had him and his brothers, Stracimir and Miroslav, expelled to Byzantium in 1167/1168. Stefan Nemanja
defeated Tihomir and his Byzantine army. Tihomir drowned in a river and the other brothers were stripped of their titles, with Nemanja becoming ruler of All
Serbia. He pardoned his brothers and Stracimir continued to rule his lands. When Stefan Nemanja besieged and retook control of Duklja in the 1180s, Stracimir
and Miroslav attacked the forces of Doclean ruler and kinsman Mihailo.
</item 8>

<item 9>
Petar Trifunović
Dr. Petar Trifunović (31 August 1910, Dubrovnik – 8 December 1980, Belgrade) was an International Grandmaster and five-times Yugoslav Champion of chess.
</item 9>

<item 10>
Dmitry Borisovich
Dmitry Borisovich (; 11 September 1253, Rostov – 1294, Rostov) was a Russian nobleman. He was the eldest of the three sons of Prince Rostov Boris Vasylkovych
from his marriage to Princess Maria Yaroslavna of Murom. He was Prince of Rostov (1278–1286 and 1288–1294) and Prince of Uglich (1285–1288).
</item 10>

<item 11>
Milena Reljin
Milena Reljin () (born May 25, 1967 in Belgrade, SR Serbia, Yugoslavia) is a Serbian rhythmic gymnast. She is the child of Mita Reljin, a basketball player and
coach, and Vukosava Milanović-Reljin, a basketball player for Radnički and later, Partizan. During her career Reljin won a record 9 consecutive Yugoslav Senior
National Titles, from 1981 to 1989.
</item 11>

<item 12>
Tilva Roš
Tilva Roš is a 2010 Serbian coming of age drama following a group of skaters from Bor, a small mining town in eastern part of Serbia, during their first summer
after finishing high school.
</item 12>

<item 13>
Ivo Visković
He was a member of the Civic Alliance of Serbia (1990-1996) and of Social Democratic Union from its foundation in 1996 until the beginning of his diplomatic
career in 2001, and has been member of the European Movement in Serbia and its Forum on International Relations (he was Forum's chairman from 2006 to 2008)
</item 13>

<item 14>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 14>

<item 15>
Late Middle Ages
At the end of the 15th century the Ottoman Empire advanced all over Southeastern Europe, eventually conquering the Byzantine Empire and extending control over
the Balkan states. Hungary was the last bastion of the Latin Christian world in the East, and fought to keep its rule over a period of two centuries. After the
tragic death of the young king Vladislaus I of Hungary during the Battle of Varna in 1444 against the Ottomans, the Kingdom was placed in the hands of count
John Hunyadi, who became Hungary's regent-governor (1446–1453). Hunyadi was considered one of the most relevant military figures of the 15th century: Pope Pius
II awarded him the title of Athleta Christi or Champion of Christ for being the only hope of resisting the Ottomans from advancing to Central and Western
Europe.
</item 15>

<item 16>
Josip Broz Tito
In 1934 the Zagreb Provincial Committee sent Tito to Vienna where all the Central Committee of the Communist Party of Yugoslavia had sought refuge. He was
appointed to the Committee and started to appoint allies to him, among them Edvard Kardelj, Milovan Đilas, Aleksandar Ranković and Boris Kidrič. In 1935, Tito
travelled to the Soviet Union, working for a year in the Balkans section of Comintern. He was a member of the Soviet Communist Party and the Soviet secret
police (NKVD). Tito was also involved in recruiting for the Dimitrov Battalion, a group of volunteers serving in the Spanish Civil War. In 1936, the Comintern
sent "Comrade Walter" (i.e. Tito) back to Yugoslavia to purge the Communist Party there. In 1937, Stalin had the Secretary-General of the CPY, Milan Gorkić,
murdered in Moscow. Subsequently Tito was appointed Secretary-General of the still-outlawed CPY.
</item 16>

<item 17>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 17>

<item 18>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 18>

<item 19>
Kaributas
Kaributas was born some time after 1350 (exact date is unknown) to Algirdas of Lithuania and Uliana of Tver. Born a pagan, around 1380 he was baptised in the
Orthodox rite and became the prince of Severian Novgorod. He adopted the Christian name of Dmitry and hence is sometimes referred to as Dmitry Korybut (a
combination of his Slavicised Lithuanian name Kaributas and his Christian name). He appeared in politics during the Lithuanian Civil War (1381–1384) when he
supported his brother Jogaila against his uncle Kęstutis and cousin Vytautas. In 1382 he began a rebellion in Severian Novgorod, engaging Kęstutis' forces so
that Jogaila could attack and capture lightly guarded Vilnius, capital of the Grand Duchy. He also witnessed the Treaty of Dubysa with the Teutonic Knights.
</item 19>

<item 20>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 20>
=== END ITEM id=5ffed58470fecb77 ===

=== ITEM id=3c77e198e13fb872 ===
Gold sentences and facts:
Sentence 0: Kentucky Tavern is a brand of straight bourbon whiskey produced by the Sazerac Company at the Barton Distillery located in Bardstown, Kentucky, who acquired the brand from United Distillers in 1995. The brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky, which entered bankruptcy in 1898 and was purchased by James Thompson in 1901 who renamed the company Glenmore Distillery Company with locations in Owensboro and Louisville, Kentucky. In 1903 The Kentucky Tavern trademark was first registered. Glenmore proved a successful and durable company, its main brand being Kentucky Tavern. It is usually produced as an 80 proof liquor, although a 100 proof is also available.
  Fact 0.0: Kentucky Tavern is a brand of straight bourbon whiskey.
  Fact 0.1: Kentucky Tavern is produced by the Sazerac Company at the Barton Distillery in Bardstown, Kentucky.
  Fact 0.2: The Sazerac Company acquired the Kentucky Tavern brand from United Distillers in 1995.
Sentence 1: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 1.0: The Kentucky Tavern brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky.
  Fact 1.1: The R. Monarch Distillery entered bankruptcy in 1898.
  Fact 1.2: James Thompson purchased the R. Monarch Distillery in 1901.
  Fact 1.3: James Thompson renamed the company Glenmore Distillery Company.
  Fact 1.4: Glenmore Distillery Company had locations in Owensboro and Louisville, Kentucky.
Sentence 2: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its original main ingredient. The drink is most traditionally a combination of
  Fact 2.0: The Kentucky Tavern trademark was first registered in 1903.
  Fact 2.1: Glenmore was a successful and durable company.
  Fact 2.2: Glenmore's main brand was Kentucky Tavern.
  Fact 2.3: Kentucky Tavern is usually produced as an 80 proof liquor.
  Fact 2.4: A 100 proof Kentucky Tavern is also available.

Retrieved items:
<item 1>
Robert P. Letcher
Robert Perkins Letcher (February 10, 1788 – January 24, 1861) was a politician and lawyer from the US state of Kentucky. He served as a U.S. Representative,
Minister to Mexico, and the 15th Governor of Kentucky. He also served in the Kentucky General Assembly where he was Speaker of the House in 1837 and 1838. A
strong supporter of the Whig Party, he was a friend of Henry Clay and John J. Crittenden.
</item 1>

<item 2>
Kentucky Tavern
Kentucky Tavern is a brand of straight bourbon whiskey produced by the Sazerac Company at the Barton Distillery located in Bardstown, Kentucky, who acquired the
brand from United Distillers in 1995. The brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky, which
entered bankruptcy in 1898 and was purchased by James Thompson in 1901 who renamed the company Glenmore Distillery Company with locations in Owensboro and
Louisville, Kentucky. In 1903 The Kentucky Tavern trademark was first registered. Glenmore proved a successful and durable company, its main brand being
Kentucky Tavern. It is usually produced as an 80 proof liquor, although a 100 proof is also available.
</item 2>

<item 3>
Thelma, Kentucky
Thelma is an unincorporated community in Johnson County, Kentucky, United States. The community was originally known as Buskirk, after a local family. But, when
the community received its first post office on June 5, 1905, it was renamed Thelma after the daughter of Warren Meek. Meek was a successful pioneer in the
newspaper field in the Big Sandy Valley. B
</item 3>

<item 4>
Fort Mitchell, Kentucky
Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
</item 4>

<item 5>
Warren, Kentucky
Warren is an unincorporated community and coal town in Knox County, Kentucky, United States. It was also known as Cumberland Station.
</item 5>

<item 6>
John Breathitt
John Breathitt (September 9, 1786 – February 21, 1834) was the 11th Governor of Kentucky. He was the first Democrat to hold this office and was the second
Kentucky governor to die in office. Shortly after his death, Breathitt County, Kentucky was created and named in his honor.
</item 6>

<item 7>
Glen, West Virginia
Glen is an unincorporated community in Clay County, West Virginia, United States. Glen is southwest of Clay. Glen has a post office with ZIP code 25088.
</item 7>

<item 8>
E. Denise Simmons
E. Denise Simmons is the former mayor of Cambridge, Massachusetts, having served her first mayoral term during the 2008–2009 term and she was the first openly
lesbian African-American mayor in the United States. The previous mayor of Cambridge, Kenneth Reeves, was the first openly gay African-American mayor in the
United States. As Cambridge mayor, Simmons served as head of the city's legislative body—while the non-elected city manager serves as the city's chief executive
officer.
</item 8>

<item 9>
Blanton's
Blanton's is a brand of bourbon whiskey produced and marketed by the Sazerac Company. It is distilled in Frankfort, Kentucky at the Buffalo Trace Distillery.
</item 9>

<item 10>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 10>
=== END ITEM id=3c77e198e13fb872 ===
