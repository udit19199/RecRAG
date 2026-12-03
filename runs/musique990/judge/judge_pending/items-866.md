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

This file has 3 items.

=== ITEM id=51eda1d03ca91d10 ===
Gold sentences and facts:
Sentence 0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 0.0: Charleston lost the status of state capital to Columbia in 1786.
  Fact 0.1: Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 0.2: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 0.3: The cotton gin made short-staple cotton profitable.
  Fact 0.4: Short-staple cotton was more easily grown in the upland areas.
  Fact 0.5: Cotton quickly became South Carolina's major export commodity.
  Fact 0.6: The Piedmont region was developed into cotton plantations.
  Fact 0.7: The sea islands and Lowcountry were already devoted to cotton plantations.
  Fact 0.8: Slaves were the primary labor force within Charleston.
  Fact 0.9: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 1: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 1.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 1.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 1.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 2: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 2.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 2.1: WWNQ serves the Columbia, South Carolina market.
  Fact 2.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 2.3: WWNQ broadcasts a country music format.
  Fact 2.4: WWNQ's format is branded as 94.3 The Dude.
Sentence 3: By 1736, there were 100 houses and as many as 450 settlers in the new town. The settlers were primarily French and German speaking Swiss Protestants from Neuchâtel and Geneva. At its peak the town likely had fewer than 600 residents. But the settlement suffered from disease and an unhealthy atmosphere. The settlers also had difficulties due to overlapping land grants. Over the next few decades many of them moved on to other towns in South Carolina, or the newly developing Georgia.
  Fact 3.0: By 1736, there were 100 houses in the new town.
  Fact 3.1: By 1736, there were as many as 450 settlers in the new town.
  Fact 3.2: The settlers were primarily French and German speaking Swiss Protestants.
  Fact 3.3: The settlers came from Neuchâtel and Geneva.
  Fact 3.4: At its peak, the town likely had fewer than 600 residents.
  Fact 3.5: The settlement suffered from disease and an unhealthy atmosphere.
  Fact 3.6: The settlers had difficulties due to overlapping land grants.
  Fact 3.7: Over the next few decades, many settlers moved on to other towns in South Carolina.
  Fact 3.8: Over the next few decades, many settlers moved on to the newly developing Georgia.

Retrieved items:
<item 1>
Purrysburg, South Carolina
By 1736, there were 100 houses and as many as 450 settlers in the new town. The settlers were primarily French and German speaking Swiss Protestants from
Neuchâtel and Geneva. At its peak the town likely had fewer than 600 residents. But the settlement suffered from disease and an unhealthy atmosphere. The
settlers also had difficulties due to overlapping land grants. Over the next few decades many of them moved on to other towns in South Carolina, or the newly
developing Georgia.
</item 1>

<item 2>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 2>

<item 3>
Greenville County, South Carolina
Greenville County is a county located in the state of South Carolina, in the United States. As of the 2010 census, the population was 451,225, making it the
most populous county in the state. In 2017, the estimated population of the county was 506,837. Its county seat is Greenville. The county is also home to the
Greenville County School District, the largest school system in South Carolina. County government is headquartered at Greenville County Square.
</item 3>

<item 4>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 4>

<item 5>
Forest Acres, South Carolina
Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South
Carolina, Metropolitan Statistical Area.
</item 5>

<item 6>
Garden City, South Carolina
Garden City, sometimes known as Garden City Beach, is a census-designated place (CDP) in Horry County, South Carolina, United States. The population was 9,209
at the 2010 census. Garden City Beach is located directly south of Surfside Beach. The developed part of the beach extends south beyond the limits of the Garden
City CDP, into Georgetown County, and ends on a peninsula at the mouth of Murrells Inlet.
</item 6>

<item 7>
Charleston, South Carolina
Charleston is the oldest and largest city in the U.S. state of South Carolina, the county seat of Charleston County, and the principal city in the Charleston --
North Charleston -- Summerville Metropolitan Statistical Area. The city lies just south of the geographical midpoint of South Carolina's coastline and is
located on Charleston Harbor, an inlet of the Atlantic Ocean formed by the confluence of the Ashley and Cooper rivers. Charleston had an estimated population of
134,385 in 2016. The estimated population of the Charleston metropolitan area, comprising Berkeley, Charleston, and Dorchester counties, was 761,155 residents
in 2016, the third - largest in the state and the 78th - largest metropolitan statistical area in the United States.
</item 7>

<item 8>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 8>

<item 9>
Charleston, South Carolina
Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the
post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more
easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations,
to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market
workers, and laborers.
</item 9>

<item 10>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 10>
=== END ITEM id=51eda1d03ca91d10 ===

=== ITEM id=0e03a79900aaf81a ===
Gold sentences and facts:
Sentence 0: 2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
  Fact 0.0: 2030: The Real Story of What Happens to America is a novel.
  Fact 0.1: 2030: The Real Story of What Happens to America is the first novel by Albert Brooks.
  Fact 0.2: Albert Brooks is an American actor.
  Fact 0.3: Albert Brooks is an American comedian.
Sentence 1: Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger (Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
  Fact 1.0: Albert Brooks acted in other writers' and directors' films during the 1980s and 1990s.
  Fact 1.1: Albert Brooks had a cameo in the opening scene of a film.
  Fact 1.2: In his cameo Albert Brooks played a driver whose passenger, Dan Aykroyd, has a shocking secret.
  Fact 1.3: Broadcast News is a hit film directed by James L. Brooks.
  Fact 1.4: Broadcast News was released in 1987.
  Fact 1.5: Albert Brooks was nominated for an Academy Award for Best Supporting Actor for Broadcast News.
  Fact 1.6: In Broadcast News Albert Brooks played an insecure, supremely ethical network TV reporter.
  Fact 1.7: In Broadcast News Albert Brooks's character asks the rhetorical question, 'Wouldn't this be a great world if insecurity and desperation made us more attractive?'
  Fact 1.8: Albert Brooks won positive notices for his role in 1998's Out of Sight.
  Fact 1.9: In Out of Sight Albert Brooks played an untrustworthy banker and ex-convict.

Retrieved items:
<item 1>
Tell the Truth and Run: George Seldes and the American Press
Tell the Truth and Run: George Seldes and the American Press is a 1996 documentary film about the author and critic George Seldes directed by Rick Goldsmith. It
was nominated for an Academy Award for Best Documentary Feature.
</item 1>

<item 2>
Prizes (novel)
Prizes is a 1995 novel written by Erich Segal. It tells stories of three principal characters: Adam Coopersmith (a genius immunologist), Sandy Raven (a cell
biologist bitter from betrayal), and Isabel Da Costa (a child prodigy who goes on to win a Nobel Prize in Physics).
</item 2>

<item 3>
2030 (novel)
2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
</item 3>

<item 4>
Robert O'Connor (author)
Robert O'Connor (born 1959) is an American novelist, hailed as one of the most promising young American novelists and the author of a novel, "Buffalo Soldiers",
the basis for the 2001 movie of the same name.
</item 4>

<item 5>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 5>

<item 6>
Graph query row:
entity: Albert Brooks
relationship: CREATED
related: 2030: The Real Story of What Happens to America
</item 6>

<item 7>
13 Hours by Air
13 Hours by Air (also known as 20 Hours by Air) is a 1936 drama film made by Paramount Pictures and directed by Mitchell Leisen. The film stars Fred MacMurray
and Joan Bennett. The screenplay was written by Kenyon Nicholson and Bogart Rogers, based on story "Wild Wings" by Bogart Rogers and Frank Mitchell Dazey. "13
Hours by Air" was also the forerunner of the disaster film, a genre featuring a complex, heavily character-driven ensemble cast film, exploring the personal
dramas and interactions that develop among the passengers and crew as they deal with a deadly onboard emergency.
</item 7>

<item 8>
Albert Brooks
Albert Lawrence Brooks (born Albert Lawrence Einstein; July 22, 1947) is an American actor, filmmaker, author, and comedian. He received an Academy Award
nomination for Best Supporting Actor for 1987's Broadcast News and was widely praised for his performance in the 2011 film Drive. His voice acting credits
include Marlin in Finding Nemo (2003) and Finding Dory (2016), and recurring guest voices for The Simpsons, including Russ Cargill in The Simpsons Movie (2007).
He has directed, written, and starred in several comedy films, such as Modern Romance (1981), Lost in America (1985), and Defending Your Life (1991). He is also
the author of 2030: The Real Story of What Happens to America (2011).
</item 8>

<item 9>
Albert Brooks
Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger
(Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting
Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and
desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
</item 9>

<item 10>
The Big Broadcast of 1936
The Big Broadcast of 1936 is a 1935 American comedy film directed by Norman Taurog, and is the second in the series of Big Broadcast movies.
</item 10>
=== END ITEM id=0e03a79900aaf81a ===

=== ITEM id=c0956b054c790bfc ===
Gold sentences and facts:
Sentence 0: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries and, typically, each new monarch conceded them further privileges. Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth. Despite having a king, Poland was called the nobility's Commonwealth because the king was elected by all interested members of hereditary nobility and Poland was considered to be the property of this class, not of the king or the ruling dynasty. This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty (first the Piasts, then the Jagiellons), and the selection by the nobility of the Polish king from among the dynasty's female-line descendants.
  Fact 0.0: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries.
  Fact 0.1: Each new monarch typically conceded further privileges to the Polish nobility.
  Fact 0.2: Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth.
  Fact 0.3: Poland was called the nobility's Commonwealth despite having a king.
  Fact 0.4: The king of Poland was elected by all interested members of the hereditary nobility.
  Fact 0.5: Poland was considered to be the property of the nobility class, not of the king or the ruling dynasty.
  Fact 0.6: This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty.
  Fact 0.7: The old royal dynasties were the Piasts and then the Jagiellons.
  Fact 0.8: The nobility selected the Polish king from among the dynasty's female-line descendants.
Sentence 1: By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled, while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political agreement.
  Fact 1.0: By the end of May, drafts were formally presented.
  Fact 1.1: In mid-June, the main Tripartite negotiations started.
  Fact 1.2: The discussion was focused on potential guarantees to central and east European countries should a German aggression arise.
  Fact 1.3: The USSR proposed to consider that a political turn towards Germany by the Baltic states would constitute an 'indirect aggression' towards the Soviet Union.
  Fact 1.4: Britain opposed such proposals.
  Fact 1.5: Britain feared the Soviets' proposed language could justify a Soviet intervention in Finland and the Baltic states.
  Fact 1.6: Britain feared the Soviets' proposed language could push Finland and the Baltic states to seek closer relations with Germany.
  Fact 1.7: The definition of 'indirect aggression' became one of the sticking points between the parties.
  Fact 1.8: By mid-July, the tripartite political negotiations effectively stalled.
  Fact 1.9: While the tripartite political negotiations stalled, the parties agreed to start negotiations on a military agreement.
  Fact 1.10: The Soviets insisted that the military agreement must be entered into simultaneously with any political agreement.
Sentence 2: The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
  Fact 2.0: The Warsaw Treaty's organization was two-fold.
  Fact 2.1: The Political Consultative Committee handled political matters of the Warsaw Treaty.
  Fact 2.2: The Combined Command of Pact Armed Forces controlled the assigned multi-national forces.
  Fact 2.3: The Combined Command of Pact Armed Forces had headquarters in Warsaw, Poland.
  Fact 2.4: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization commands and controls all the military forces of the member countries.
  Fact 2.5: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Minister of Defense of the USSR.
  Fact 2.6: The Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR.
  Fact 2.7: The Warsaw Treaty was ostensibly an international collective security alliance.
  Fact 2.8: The USSR dominated the Warsaw Treaty armed forces.

Retrieved items:
<item 1>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 1>

<item 2>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 2>

<item 3>
Warsaw Pact
The strategy behind the formation of the Warsaw Pact was driven by the desire of the Soviet Union to dominate Central and Eastern Europe. This policy was driven
by ideological and geostrategic reasons. Ideologically, the Soviet Union arrogated the right to define socialism and communism and act as the leader of the
global socialist movement. A corollary to this idea was the necessity of intervention if a country appeared to be violating core socialist ideas and Communist
Party functions, which was explicitly stated in the Brezhnev Doctrine. Geostrategic principles also drove the Soviet Union to prevent invasion of its territory
by Western European powers.
</item 3>

<item 4>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 4>

<item 5>
Molotov–Ribbentrop Pact
By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to
central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states
would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could
justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition
of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled,
while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political
agreement.
</item 5>

<item 6>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 6>

<item 7>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 7>

<item 8>
Warsaw Pact
While the Warsaw Pact was established as a balance of power or counterweight to NATO, there was no direct confrontation between them. Instead, the conflict was
fought on an ideological basis. Both NATO and the Warsaw Pact led to the expansion of military forces and their integration into the respective blocs. The
Warsaw Pact's largest military engagement was Warsaw Pact invasion of Czechoslovakia (with the participation of all Pact nations except Romania and Albania).
The Pact failed to function when the Revolutions of 1989 spread through Eastern Europe, beginning with the Solidarity movement in Poland and its success in June
1989.
</item 8>

<item 9>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 9>

<item 10>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 10>
=== END ITEM id=c0956b054c790bfc ===
