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

=== ITEM id=9db112383e4666ee ===
Gold sentences and facts:
Sentence 0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 0.0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice
  Fact 0.1: Tito's 1968 offer to Dubček applied if Dubček needed help in facing down the Soviets
  Fact 0.2: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović
  Fact 0.3: Tito removed Gošnjak and Hamović in the aftermath of the invasion of Czechoslovakia
  Fact 0.4: Tito removed Gošnjak and Hamović due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia
Sentence 1: The 1939 German ultimatum to Lithuania was an oral ultimatum which Joachim von Ribbentrop, Foreign Minister of Nazi Germany, presented to Juozas Urbšys, Foreign Minister of Lithuania on 20 March 1939. The Germans demanded that Lithuania give up the Klaipėda Region (also known as the Memel Territory) which had been detached from Germany after World War I, or the Wehrmacht would invade Lithuania. The Lithuanians had been expecting the demand after years of rising tension between Lithuania and Germany, increasing pro-Nazi propaganda in the region, and continued German expansion. It was issued just five days after the Nazi occupation of Czechoslovakia. The 1924 Klaipėda Convention had guaranteed the protection of the status quo in the region, but the four signatories to that convention did not offer any material assistance. The United Kingdom and France followed a policy of appeasement, while Italy and Japan openly supported Germany, and Lithuania was forced to accept the ultimatum on 22 March. It proved to be the last territorial acquisition for Germany before World War II, producing a major downturn in Lithuania's economy and escalating pre-war tensions for Europe as a whole.
  Fact 1.0: The 1939 German ultimatum to Lithuania was an oral ultimatum
  Fact 1.1: Joachim von Ribbentrop, Foreign Minister of Nazi Germany, presented the 1939 ultimatum to Juozas Urbšys, Foreign Minister of Lithuania
  Fact 1.2: The 1939 German ultimatum was presented on 20 March 1939
  Fact 1.3: The Germans demanded that Lithuania give up the Klaipėda Region (also known as the Memel Territory)
  Fact 1.4: The Klaipėda Region had been detached from Germany after World War I
  Fact 1.5: The Wehrmacht would invade Lithuania if Lithuania refused the demand
  Fact 1.6: The Lithuanians had been expecting the demand after years of rising tension between Lithuania and Germany
  Fact 1.7: Tension had been rising due to increasing pro-Nazi propaganda in the region
  Fact 1.8: Tension had been rising due to continued German expansion
  Fact 1.9: The ultimatum was issued just five days after the Nazi occupation of Czechoslovakia
  Fact 1.10: The 1924 Klaipėda Convention had guaranteed the protection of the status quo in the region
  Fact 1.11: The four signatories to the 1924 Klaipėda Convention did not offer any material assistance
  Fact 1.12: The United Kingdom and France followed a policy of appeasement
  Fact 1.13: Italy and Japan openly supported Germany
  Fact 1.14: Lithuania was forced to accept the ultimatum on 22 March
  Fact 1.15: The 1939 German ultimatum was the last territorial acquisition for Germany before World War II
  Fact 1.16: The 1939 German ultimatum produced a major downturn in Lithuania's economy
  Fact 1.17: The 1939 German ultimatum escalated pre-war tensions for Europe as a whole
Sentence 2: The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003), later Serbia and Montenegro (2003–2006).
  Fact 2.0: The word 'Slavs' was used in the national anthem of the Slovak Republic (1939–1945)
  Fact 2.1: The word 'Slavs' was used in the national anthem of Yugoslavia (1943–1992)
  Fact 2.2: The word 'Slavs' was used in the national anthem of the Federal Republic of Yugoslavia (1992–2003)
  Fact 2.3: The word 'Slavs' was used in the national anthem of Serbia and Montenegro (2003–2006), which later succeeded the Federal Republic of Yugoslavia
Sentence 3: Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
  Fact 3.0: The army is currently divided into the Regular Army, the Army Reserve, and the Army National Guard
  Fact 3.1: The army is divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor
  Fact 3.2: Before 1903, members of the National Guard were considered state soldiers unless federalized (activated) by the President
  Fact 3.3: Since the Militia Act of 1903, all National Guard soldiers have held dual status
  Fact 3.4: Under dual status, National Guardsmen serve under the authority of the governor of their state or territory
  Fact 3.5: Under dual status, when activated, National Guardsmen serve as a reserve of the U.S. Army under the authority of the President

Retrieved items:
<item 1>
History of Latvia
Seven months later, the Soviet foreign minister Vyacheslav Molotov accused the Baltic states of conspiracy against the Soviet Union. On June 16, 1940,
threatening an invasion, Soviet Union issued an ultimatum demanding that the government be replaced and that an unlimited number of Soviet troops be admitted.
Knowing that the Red Army had entered Lithuania a day before, that its troops were massed along the eastern border and mindful of the Soviet military bases in
Western Latvia, the government acceded to the demands, and Soviet troops occupied the country on June 17. Staged elections were held July 14 -- 15, 1940, whose
results were announced in Moscow 12 hours before the polls closed; Soviet documents show the election results were forged. The newly elected ``People's Assembly
''declared Latvia a Socialist Soviet Republic and applied for admission into the Soviet Union on July 21. Latvia was incorporated into the Soviet Union on
August 5, 1940. Latvian diplomatic service continued to function in exile while the republic was under the Soviet control.
</item 1>

<item 2>
Fair Antigua, We Salute Thee
``Fair Antigua, We Salute Thee ''is the national anthem of Antigua and Barbuda. Written by Novelle Hamilton Richards and composed by Walter Garnet Picart
Chambers, it was adopted as the anthem in 1967 while Antigua and Barbuda were still a British colony. It was adopted as the national anthem upon independence in
1981.`` God Save the Queen'' is still the royal anthem.
</item 2>

<item 3>
Red Army
The Workers' and Peasants' Red Army, frequently shortened to Red Army, was the army and the air force of the Russian Soviet Federative Socialist Republic and,
after 1922, the Union of Soviet Socialist Republics. The army was established immediately after the 1917 October Revolution. The Bolsheviks raised an army to
oppose the military confederations (especially the various groups collectively known as the White Army) of their adversaries during the Russian Civil War.
Beginning in February 1946, the Red Army, along with the Soviet Navy, embodied the main component of the Soviet Armed Forces; taking the official name of
"Soviet Army", until its dissolution in December 1991. The former official name "Red Army" continued to be used as a nickname by both sides throughout the Cold
War.
</item 3>

<item 4>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 4>

<item 5>
Warsaw Pact
The strategy behind the formation of the Warsaw Pact was driven by the desire of the Soviet Union to dominate Central and Eastern Europe. This policy was driven
by ideological and geostrategic reasons. Ideologically, the Soviet Union arrogated the right to define socialism and communism and act as the leader of the
global socialist movement. A corollary to this idea was the necessity of intervention if a country appeared to be violating core socialist ideas and Communist
Party functions, which was explicitly stated in the Brezhnev Doctrine. Geostrategic principles also drove the Soviet Union to prevent invasion of its territory
by Western European powers.
</item 5>

<item 6>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 6>

<item 7>
Anti-aircraft warfare
From the early 1930s eight countries developed radar, these developments were sufficiently advanced by the late 1930s for development work on sound locating
acoustic devices to be generally halted, although equipment was retained. Furthermore, in Britain the volunteer Observer Corps formed in 1925 provided a network
of observation posts to report hostile aircraft flying over Britain. Initially radar was used for airspace surveillance to detect approaching hostile aircraft.
However, the German Würzburg radar was capable of providing data suitable for controlling AA guns and the British AA No 1 Mk 1 GL radar was designed to be used
on AA gun positions.
</item 7>

<item 8>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
</item 8>

<item 9>
The Stars and Stripes Forever
In his autobiography, Marching Along, Sousa wrote that he composed the march on Christmas Day, 1896. He was on an ocean liner on his way home from a vacation
with his wife in Europe and had just learned of the recent death of David Blakely, the manager of the Sousa Band. He composed the march in his head and
committed the notes to paper on arrival in the United States. It was first performed at Willow Grove Park, just outside Philadelphia, on May 14, 1897, and was
immediately greeted with enthusiasm. Following an Act of Congress in 1987, it was officially adopted as the national march of the United States of America.
</item 9>

<item 10>
Operation Storm
The HV was supported by the Croatian special police advancing from the Velebit Mountain, and the ARBiH located in the Bihać pocket, in the Army of the Republic
of Serb Krajina's (ARSK) rear. The battle, launched to restore Croatian control of of territory, representing 18.4% of the territory it claimed, and Bosnian
control of Western Bosnia, was the largest European land battle since the Second World War. Operation Storm commenced at dawn on 4 August 1995 and was declared
complete on the evening of 7 August, despite significant mopping-up operations against pockets of resistance lasting until 14 August.
</item 10>

<item 11>
Anti-aircraft warfare
Passive air defence is defined by NATO as "Passive measures taken for the physical defence and protection of personnel, essential installations and equipment in
order to minimize the effectiveness of air and/or missile attack". It remains a vital activity by ground forces and includes camouflage and concealment to avoid
detection by reconnaissance and attacking aircraft. Measures such as camouflaging important buildings were common in the Second World War. During the Cold War
the runways and taxiways of some airfields were painted green.
</item 11>

<item 12>
27th (Home Counties) Anti-Aircraft Brigade
27th (Home Counties) Anti-Aircraft Brigade (27 AA Bde) was an Air Defence formation of the British Army in World War II that served in The Blitz and later
converted to infantry.
</item 12>

<item 13>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 13>

<item 14>
Battle of the Dalmatian Channels
The Battle of the Dalmatian Channels was a three-day confrontation between three tactical groups of Yugoslav Navy ships and coastal artillery, and a detachment
of naval commandos of the Croatian Navy fought on 14–16 November 1991 during the Croatian War of Independence. On 14 November, the commandos torpedoed the
"Mirna"-class patrol boat PČ-176 "Mukos" close to the island of Brač in the Split Channel of the Adriatic Sea, prompting a Yugoslav naval bombardment of Brač
and Šolta Island the same day. The drifting "Mukos" was salvaged by Croatian civilian boats and was beached at Nečujam bay.
</item 14>

<item 15>
Molotov–Ribbentrop Pact
Soviet propaganda and representatives went to great lengths to minimize the importance of the fact that they had opposed and fought against the Nazis in various
ways for a decade prior to signing the Pact. Upon signing the pact, Molotov tried to reassure the Germans of his good intentions by commenting to journalists
that "fascism is a matter of taste". For its part, Nazi Germany also did a public volte-face regarding its virulent opposition to the Soviet Union, though
Hitler still viewed an attack on the Soviet Union as "inevitable".[citation needed]
</item 15>

<item 16>
Molotov–Ribbentrop Pact
At the beginning of the 1930s, the Nazi Party's rise to power increased tensions between Germany and the Soviet Union along with other countries with ethnic
Slavs, who were considered "Untermenschen" (inferior) according to Nazi racial ideology. Moreover, the anti-Semitic Nazis associated ethnic Jews with both
communism and financial capitalism, both of which they opposed. Consequently, Nazi theory held that Slavs in the Soviet Union were being ruled by "Jewish
Bolshevik" masters. In 1934, Hitler himself had spoken of an inescapable battle against both Pan-Slavism and Neo-Slavism, the victory in which would lead to
"permanent mastery of the world", though he stated that they would "walk part of the road with the Russians, if that will help us." The resulting manifestation
of German anti-Bolshevism and an increase in Soviet foreign debts caused German–Soviet trade to dramatically decline.
</item 16>

<item 17>
Northern Seven Years' War
Later that summer, the Russians invaded Memel with 75,000 troops. Memel had one of the strongest fortresses in Prussia. However, after five days of artillery
bombardment the Russian army was able to storm it. The Russians then used Memel as a base to invade East Prussia and defeated a smaller Prussian force in the
fiercely contested Battle of Gross-Jägersdorf on 30 August 1757. However, it was not yet able to take Königsberg and retreated soon afterward. Still, it was a
new threat to Prussia. Not only was Frederick forced to break off his invasion of Bohemia, he was now forced to withdraw further into Prussian-controlled
territory. His defeats on the battlefield brought still more opportunist nations into the war. Sweden declared war on Prussia and invaded Pomerania with 17,000
men. Sweden felt this small army was all that was needed to occupy Pomerania and felt the Swedish army would not need to engage with the Prussians because the
Prussians were occupied on so many other fronts.
</item 17>

<item 18>
Slavs
The first half of the 20th century in Russia and the Soviet Union was marked by a succession of wars, famines and other disasters, each accompanied by
large-scale population losses. Stephen J. Lee estimates that, by the end of World War II in 1945, the Russian population was about 90 million fewer than it
could have been otherwise.
</item 18>

<item 19>
Franco-Prussian War
To relieve pressure from the expected German attack into Alsace-Lorraine, Napoleon III and the French high command planned a seaborne invasion of northern
Germany as soon as war began. The French expected the invasion to divert German troops and to encourage Denmark to join in the war, with its 50,000-strong army
and the Royal Danish Navy. It was discovered that Prussia had recently built defences around the big North German ports, including coastal artillery batteries
with Krupp heavy artillery, which with a range of 4,000 yards (3,700 m), had double the range of French naval guns. The French Navy lacked the heavy guns to
engage the coastal defences and the topography of the Prussian coast made a seaborne invasion of northern Germany impossible.
</item 19>

<item 20>
Battle of the Atlantic
As an island nation, the United Kingdom was highly dependent on imported goods. Britain required more than a million tons of imported material per week in order
to be able to survive and fight. In essence, the Battle of the Atlantic was a tonnage war: the Allied struggle to supply Britain and the Axis attempt to stem
the flow of merchant shipping that enabled Britain to keep fighting. From 1942 onwards, the Axis also sought to prevent the build - up of Allied supplies and
equipment in the British Isles in preparation for the invasion of occupied Europe. The defeat of the U-boat threat was a pre-requisite for pushing back the
Axis. The outcome of the battle was a strategic victory for the Allies -- the German blockade failed -- but at great cost: 3,500 merchant ships and 175 warships
were sunk in the Atlantic for the loss of 783 U-boats (the majority being Type VII submarines) and 47 German surface warships, including 4 battleships
(Scharnhorst, Bismarck, Gneisenau, and Tirpitz), 9 cruisers, 7 raiders, and 27 destroyers.
</item 20>

<item 21>
Dad's Army
The show's theme tune, ``Who do you think you are kidding, Mr Hitler? ''was Jimmy Perry's idea, intended as a gentle pastiche of wartime songs. It was the only
pastiche in the series, as the other music used was contemporary to the 1940s. Perry wrote the lyrics himself and composed the music with Derek Taverner. Perry
persuaded one of his childhood idols, wartime entertainer Bud Flanagan, to sing the theme for 100 guineas. Flanagan died less than a year after the recording.
At the time it was widely believed to be a wartime song.
</item 21>

<item 22>
1939 German ultimatum to Lithuania
In January 1928, after long and difficult negotiations, Germany and Lithuania signed a border treaty, which left Klaipėda on the Lithuanian side. However,
tensions began rising in the 1930s after the Weimar Republic was replaced with Nazi Germany. An especially tense period came in February 1934 when the
Lithuanian government arrested dozens of pro-Nazi activists. In response to these arrests and trials, Germany declared a boycott of Lithuanian agricultural
imports. The boycott caused an economic crisis in Suvalkija (southern Lithuania), where farmers organized violent protests. However, after the plebiscite in
Saar most of the pro-Nazi prisoners received amnesty. In the wake of the amnesties, Lithuanian prestige suffered both abroad and in Klaipėda, allowing Germany
to strengthen its influence in the region.
</item 22>

<item 23>
Korean War
In contrast, the ROK Army defenders were relatively unprepared and ill-equipped. In South to the Naktong, North to the Yalu (1961), R.E. Appleman reports the
ROK forces' low combat readiness as of 25 June 1950. The ROK Army had 98,000 soldiers (65,000 combat, 33,000 support), no tanks (they had been requested from
the U.S. military, but requests were denied), and a 22-piece air force comprising 12 liaison-type and 10 AT6 advanced-trainer airplanes. There were no large
foreign military garrisons in Korea at the time of the invasion, but there were large U.S. garrisons and air forces in Japan.
</item 23>

<item 24>
Battle of Osijek
The Battle of Osijek () was the artillery bombardment of the Croatian city of Osijek by the Yugoslav People's Army (JNA) which took place from August 1991 to
June 1992 during the Croatian War of Independence. Shelling peaked in late November and December 1991, then diminished in 1992 after the Vance plan was accepted
by the combatants. Airstrikes and attacks by JNA infantry and armored units against targets in the city accompanied the bombardment, which caused approximately
800 deaths and resulted in a large portion of the city's population leaving. Croatian sources estimated that 6,000 artillery shells were fired against Osijek
over the period.
</item 24>

<item 25>
LSV Berlin
As the tide of the war turned against Germany and Allied forces invaded the country, most military football sides were disbanded. "LSV Berlin" was lost in
September 1944, before the start of the 1944–45 season, its place in the Oberliga being taken by "SG OrPo Berlin".
</item 25>

<item 26>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 26>

<item 27>
Territory of the Saar Basin
The Territory of the Saar Basin (, ; ) was a region of Germany occupied and governed by the United Kingdom and France from 1920 to 1935 under a League of
Nations mandate. It had its own flag (adopted on July 28, 1920): a blue, white, and black horizontal tricolour. The blue and white stood for Bavaria, and white
and black for Prussia, out of whose lands the Saar Territory was formed. Initially, the occupation was under the auspices of the Treaty of Versailles. Its
population in 1933 was 812,000, and its capital was Saarbrücken. The territory closely corresponds with the modern German state of Saarland, but was slightly
smaller in area. After a plebiscite was held in 1935, it was returned to Germany.
</item 27>

<item 28>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 28>

<item 29>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 29>

<item 30>
1939 German ultimatum to Lithuania
Klaipėda (German: Memel), an important seaport in East Prussia, was detached from Germany by Article 28 of the Treaty of Versailles and was governed by the
Allies according to Article 99. France assumed administration of the region while Lithuania continued to lobby for its control, claiming that it should belong
to Lithuania as it had a significant Lithuanian population (see Lithuania Minor) and was that country's only access to the Baltic Sea. Poland also laid claim to
the territory. As the Allies were hesitant to make a decision and it seemed that the region would remain a free state much like the Free City of Danzig,
Lithuania took the initiative and organized the Klaipėda Revolt in January 1923. Soviet Russia and Germany supported the action. The region, as an autonomous
territory with its own parliament (Klaipėda Parliament), was attached to Lithuania. The region covered about 2,400 km² and had a population of approximately
140,000.During the 1920s, Lithuania and Germany maintained a relatively normal relationship as they were united by anti-Polish sentiment.
</item 30>

<item 31>
15th Infantry Division Bergamo
The 15th Infantry Division Bergamo was an infantry division of the Italian Army during World War II. It was formed 24 May 1939 in Opatija.
</item 31>

<item 32>
United States declaration of war on Germany (1917)
On April 2, 1917, President Woodrow Wilson asked a special joint session of the United States Congress for a declaration of war against the German Empire.
Congress responded with the declaration on April 6.
</item 32>

<item 33>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 33>

<item 34>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 34>

<item 35>
Molotov–Ribbentrop Pact
In August 1940, the Soviet Union briefly suspended its deliveries under their commercial agreement after their relations were strained following disagreement
over policy in Romania, the Soviet war with Finland, Germany falling behind in its deliveries of goods under the pact and with Stalin worried that Hitler's war
with the West might end quickly after France signed an armistice. The suspension created significant resource problems for Germany. By the end of August,
relations improved again as the countries had redrawn the Hungarian and Romanian borders, settled some Bulgarian claims and Stalin was again convinced that
Germany would face a long war in the west with Britain's improvement in its air battle with Germany and the execution of an agreement between the United States
and Britain regarding destroyers and bases. However, in late August, Germany arranged its own occupation of Romania, targeting oil fields. The move raised
tensions with the Soviets, who responded that Germany was supposed to have consulted with the Soviet Union under Article III of the Molotov–Ribbentrop Pact.
</item 35>

<item 36>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 36>

<item 37>
Pledge of Allegiance
In 1923, the National Flag Conference called for the words ``my Flag ''to be changed to`` the Flag of the United States,'' so that new immigrants would not
confuse loyalties between their birth countries and the US. The words ``of America ''were added a year later. Congress officially recognized the Pledge for the
first time, in the following form, on June 22, 1942:
</item 37>

<item 38>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 38>

<item 39>
Military history of New Zealand during World War II
There was also a strong sentimental link between the former British colony and the United Kingdom, with many seeing Britain as the ``mother country ''or``
Home''. The New Zealand Prime Minister of the time Michael Joseph Savage summed this up at the outbreak of war with a broadcast on 5 September (largely written
by the Solicitor - General Henry Cornish) that became a popular cry in New Zealand during the war:
</item 39>

<item 40>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 40>

<item 41>
Military history of the United States during World War II
On 11 December 1941, Adolf Hitler and Nazi Germany declared war against the United States, the same day that the United States declared war on Germany and
Italy.
</item 41>

<item 42>
German military administration in occupied France during World War II
Military Administration in France Militärverwaltung in Frankreich Occupation de la France par l'Allemagne 1940 -- 1944 Flag Emblem German (pink) and Italian
(green) occupation zones of France: the zone occupée, the zone libre, the zone interdite, the Military Administration in Belgium and Northern France, and
annexed Alsace - Lorraine. Status Territory under German military administration Capital Paris Military Commander 1940 -- 1942 Otto von Stülpnagel 1942 -- 1944
Carl - Heinrich von Stülpnagel 1944 Karl Kitzinger Historical era World War II Second Compiègne armistice 22 June 1940 Case Anton 11 November 1942 Liberation of
Paris 25 August 1944 Preceded by Succeeded by French Third Republic Provisional Government of the French Republic
</item 42>

<item 43>
Greece
Greece was eventually occupied by the Nazis who proceeded to administer Athens and Thessaloniki, while other regions of the country were given to Nazi Germany's
partners, Fascist Italy and Bulgaria. The occupation brought about terrible hardships for the Greek civilian population. Over 100,000 civilians died of
starvation during the winter of 1941–1942, tens of thousands more died because of reprisals by Nazis and collaborators, the country's economy was ruined and the
great majority of Greek Jews were deported and murdered in Nazi concentration camps. The Greek Resistance, one of the most effective resistance movements in
Europe fought vehemently against the Nazis and their collaborators. The German occupiers committed numerous atrocities, mass executions, and wholesale slaughter
of civilians and destruction of towns and villages in reprisals. In the course of the concerted anti-guerrilla campaign, hundreds of villages were
systematically torched and almost 1,000,000 Greeks left homeless. In total, the Germans executed some 21,000 Greeks, the Bulgarians 40,000 and the Italians
9,000.
</item 43>

<item 44>
25th Panzer Division (Wehrmacht)
The 25th Panzer Division, nicknamed 'Mondschein' (Moonshine), was a German tank formation during World War II. It was one of the many under strength Panzer
divisions the Germans formed during the last years of the war.
</item 44>

<item 45>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 45>

<item 46>
Slavs
Because of the vastness and diversity of the territory occupied by Slavic people, there were several centers of Slavic consolidation. In the 19th century,
Pan-Slavism developed as a movement among intellectuals, scholars, and poets, but it rarely influenced practical politics and did not find support in some
nations that had Slavic origins. Pan-Slavism became compromised when the Russian Empire started to use it as an ideology justifying its territorial conquests in
Central Europe as well as subjugation of other ethnic groups of Slavic origins such as Poles and Ukrainians, and the ideology became associated with Russian
imperialism. The common Slavic experience of communism combined with the repeated usage of the ideology by Soviet propaganda after World War II within the
Eastern bloc (Warsaw Pact) was a forced high-level political and economic hegemony of the USSR dominated by Russians. A notable political union of the 20th
century that covered most South Slavs was Yugoslavia, but it ultimately broke apart in the 1990s along with the Soviet Union.
</item 46>

<item 47>
United States Army
Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air
Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers
unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen
under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
</item 47>

<item 48>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 48>

<item 49>
Allies of World War II
The Allies of World War II, called the United Nations from the 1 January 1942 declaration, were the countries that together opposed the Axis powers during the
Second World War (1939 -- 1945). The Allies promoted the alliance as seeking to stop German, Japanese and Italian aggression.
</item 49>

<item 50>
SS.11
During the Arab-Israeli War of 1967, the Israeli Army was equipped with a large number of SS.11s supplied by France. SS.11 saw action in 1967 during Six-Day
War, for instance during the battle of Abu-Ageila.
</item 50>

<item 51>
Battle of the Atlantic
The Battle of the Atlantic was the longest continuous military campaign in World War II, running from 1939 to the defeat of Nazi Germany in 1945, and was a
major part of the Naval history of World War II. At its core was the Allied naval blockade of Germany, announced the day after the declaration of war, and
Germany's subsequent counter-blockade. It was at its height from mid-1940 through to the end of 1943.
</item 51>

<item 52>
Molotov–Ribbentrop Pact
The stated clauses of the Nazi-Soviet non-aggression pact were a guarantee of non-belligerence by each party towards the other, and a written commitment that
neither party would ally itself to, or aid, an enemy of the other party. In addition to stipulations of non-aggression, the treaty included a secret protocol
that divided territories of Romania, Poland, Lithuania, Latvia, Estonia, and Finland into German and Soviet "spheres of influence", anticipating potential
"territorial and political rearrangements" of these countries. Thereafter, Germany invaded Poland on 1 September 1939. After the Soviet–Japanese ceasefire
agreement took effect on 16 September, Stalin ordered his own invasion of Poland on 17 September. Part of southeastern (Karelia) and Salla region in Finland
were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania, and parts of Romania (Bessarabia,
Northern Bukovina, and the Hertza region). Concern about ethnic Ukrainians and Belarusians had been proffered as justification for the Soviet invasion of
Poland.
</item 52>

<item 53>
Southern Europe
The Nazi regime under Adolf Hitler came to power in 1933, and along with Mussolini's Italy sought to gain control of the continent by the Second World War.
Following the Allied victory in the Second World War, Europe was divided by the Iron Curtain. The countries in Southeastern Europe were dominated by the Soviet
Union and became communist states. The major non-communist Southern European countries joined a US-led military alliance (NATO) and formed the European Economic
Community amongst themselves. The countries in the Soviet sphere of influence joined the military alliance known as the Warsaw Pact and the economic bloc called
Comecon. Yugoslavia was neutal.
</item 53>

<item 54>
Ukraine
Following the Invasion of Poland in September 1939, German and Soviet troops divided the territory of Poland. Thus, Eastern Galicia and Volhynia with their
Ukrainian population became part of Ukraine. For the first time in history, the nation was united.In 1940, the Soviets annexed Bessarabia and northern Bukovina.
The Ukrainian SSR incorporated the northern and southern districts of Bessarabia, northern Bukovina, and the Hertsa region. But it ceded the western part of the
Moldavian Autonomous Soviet Socialist Republic to the newly created Moldavian Soviet Socialist Republic. These territorial gains of the USSR were
internationally recognized by the Paris peace treaties of 1947.
</item 54>

<item 55>
Warsaw Pact
While the Warsaw Pact was established as a balance of power or counterweight to NATO, there was no direct confrontation between them. Instead, the conflict was
fought on an ideological basis. Both NATO and the Warsaw Pact led to the expansion of military forces and their integration into the respective blocs. The
Warsaw Pact's largest military engagement was Warsaw Pact invasion of Czechoslovakia (with the participation of all Pact nations except Romania and Albania).
The Pact failed to function when the Revolutions of 1989 spread through Eastern Europe, beginning with the Solidarity movement in Poland and its success in June
1989.
</item 55>

<item 56>
Molotov–Ribbentrop Pact
Stalin's invasion of Bukovina in 1940 violated the pact, as it went beyond the Soviet sphere of influence agreed with the Axis.
</item 56>

<item 57>
Battle of Gnila Lipa
The Battle of Gnila Lipa took place early in the World War I on 29–30 August 1914, when the Imperial Russian Army invaded Galicia and engaged the defending
Austro-Hungarian Army. It was part of a larger series of battles known collectively as the Battle of Galicia. The battle ended in a defeat of the
Austro-Hungarian forces.
</item 57>

<item 58>
Viktor Dankl von Krasnik
Viktor Julius Ignaz Ferdinand Graf Dankl von Krásnik (Born as Viktor Dankl; 18 September 18548 January 1941) was a highly decorated Austro-Hungarian officer who
reached the pinnacle of his service during World War I with promotion to the rare rank of Colonel General ("Generaloberst"). His successful career met an abrupt
end in 1916 due to both his performance on the Italian front and health issues. After the war he would be a vocal apologist for both his country's war record
and the dethroned Habsburg monarchy.
</item 58>

<item 59>
United States Army
The army is led by a civilian Secretary of the Army, who has the statutory authority to conduct all the affairs of the army under the authority, direction and
control of the Secretary of Defense. The Chief of Staff of the Army, who is the highest-ranked military officer in the army, serves as the principal military
adviser and executive agent for the Secretary of the Army, i.e., its service chief; and as a member of the Joint Chiefs of Staff, a body composed of the service
chiefs from each of the four military services belonging to the Department of Defense who advise the President of the United States, the Secretary of Defense,
and the National Security Council on operational military matters, under the guidance of the Chairman and Vice Chairman of the Joint Chiefs of Staff. In 1986,
the Goldwater–Nichols Act mandated that operational control of the services follows a chain of command from the President to the Secretary of Defense directly
to the unified combatant commanders, who have control of all armed forces units in their geographic or function area of responsibility. Thus, the secretaries of
the military departments (and their respective service chiefs underneath them) only have the responsibility to organize, train and equip their service
components.
</item 59>

<item 60>
Military history of the United States during World War II
The military history of the United States in World War II covers the war against Germany, Italy, Japan and starting with the 7 December 1941 attack on Pearl
Harbor. During the first two years of World War II, the United States had maintained formal neutrality as made officially in the Quarantine Speech delivered by
U.S. President Franklin D. Roosevelt in 1937, while supplying Britain, the Soviet Union, and China with war material through the Lend - Lease Act which was
signed into law on 11 March 1941, as well as deploying the U.S. military to replace the British invasion forces in Iceland. In the Pacific Theater, there was
unofficial early U.S. combat activity such as the Flying Tigers. The U.S. economic sanctions on Japan, as part of the effort to deter Japanese military
aggression in Asia and the Pacific, was a major cause of the Japanese attack on Pearl Harbor.
</item 60>

<item 61>
Molotov–Ribbentrop Pact
In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had
little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany.
Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler
had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the
east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
</item 61>

<item 62>
Allies of World War II
At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British
India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start
of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having
cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941
after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on
Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
</item 62>

<item 63>
Iron Curtain
The Iron Curtain took physical shape in the form of border defenses between the countries of western and eastern Europe. These were some of the most heavily
militarised areas in the world, particularly the so - called ``inner German border ''-- commonly known as die Grenze in German -- between East and West Germany.
The inner German border was marked in rural areas by double fences made of steel mesh (expanded metal) with sharp edges, while near urban areas a high concrete
barrier similar to the Berlin Wall was built. The installation of the Wall in 1961 brought an end to a decade during which the divided capital of divided
Germany was one of the easiest places to move west across the Iron Curtain.
</item 63>

<item 64>
Indian National Army
The Indian National Army (INA; Azad Hind Fauj / ˈɑːzɑːð ˈhinð ˈfɔːdʒ /; lit.: Free Indian Army) was an armed force formed by Indian nationalists in 1942 in
Southeast Asia during World War II. Its aim was to secure Indian independence from British rule. It formed an alliance with Imperial Japan in the latter's
campaign in the Southeast Asian theatre of WWII. The army was first formed in 1942 under Mohan Singh, by Indian PoWs of the British - Indian Army captured by
Japan in the Malayan campaign and at Singapore. This first INA collapsed and was disbanded in December that year after differences between the INA leadership
and the Japanese military over its role in Japan's war in Asia. It was revived under the leadership of Subhas Chandra Bose after his arrival in Southeast Asia
in 1943. The army was declared to be the army of Bose's Arzi Hukumat - e-Azad Hind (the Provisional Government of Free India).
</item 64>

<item 65>
Art theft and looting during World War II
Art theft and looting occurred on a massive scale during World War II. It originated with the policies of the Axis countries, primarily Nazi Germany and Japan,
which systematically looted occupied territories. Near the end of the war the Soviet Union, in turn, began looting reclaimed and occupied territories. "The
grand scale of looted artwork by the Nazis has resulted in the loss of many pieces being scattered across the world." (Minyard, 2007)
</item 65>

<item 66>
Military history of the United States
World War II holds a special place in the American psyche as the country's greatest triumph, and the U.S. military personnel of World War II are frequently
referred to as "the Greatest Generation." Over 16 million served (about 11% of the population), and over 400,000 died during the war. The U.S. emerged as one of
the two undisputed superpowers along with the Soviet Union, and unlike the Soviet Union, the U.S. homeland was virtually untouched by the ravages of war. During
and following World War II, the United States and Britain developed an increasingly strong defense and intelligence relationship. Manifestations of this include
extensive basing of U.S. forces in the UK, shared intelligence, shared military technology (e.g. nuclear technology), and shared procurement.
</item 66>

<item 67>
Slavs
Pan-Slavism, a movement which came into prominence in the mid-19th century, emphasized the common heritage and unity of all the Slavic peoples. The main focus
was in the Balkans where the South Slavs had been ruled for centuries by other empires: the Byzantine Empire, Austria-Hungary, the Ottoman Empire, and Venice.
The Russian Empire used Pan-Slavism as a political tool; as did the Soviet Union, which gained political-military influence and control over most
Slavic-majority nations between 1945 and 1948 and retained a hegemonic role until the period 1989–1991.
</item 67>

<item 68>
Finnish Navy
When the Winter War broke out the Finnish Navy moved to occupy the de-militarized Åland Islands and to protect merchant shipping. In the first month of the war,
battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto. At Koivisto and Hanko, the batteries forced Soviet
battleships to retire with damage. Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed. In December 1939 the ice
became so thick that only the ice-breakers could still move. The two coastal defence ships were moved to the harbour in Turku where they were used to strengthen
the air-defences of the city. They remained there for the rest of the war.
</item 68>

<item 69>
Georgia State Defense Force
The Georgia State Defense Force (GSDF, GASDF, or SDF) is an unpaid, volunteer component of the Georgia Department of Defense, serving in support of the national
and state constitutions under direction of the governor and the adjutant general of Georgia. As a State Defense Force, members serve alongside the Georgia Army
National Guard and the Georgia Air National Guard.
</item 69>

<item 70>
Declaration of war by the United States
The last time the United States declared war on any nation was in 1942, when war was declared against Axis - allied Hungary, Bulgaria, and Romania, because
President Franklin Roosevelt thought it was improper to engage in hostilities against a country without a declaration of war. Since then, every American
president has used military force without a declaration of war.
</item 70>

<item 71>
6th Guards Motor Rifle Division
In an exchange of numbers, the 6th Guards Lvov Motor Rifle Division (First Formation) in Germany in 1985 became the 90th Guards Tank Division, while the 90th
Guards Tank Division became the 6th Guards Motor Rifle Division. The division in Poland disbanded a tank regiment and formed a motor rifle regiment, while the
division in Germany formed a tank regiment.
</item 71>

<item 72>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 72>

<item 73>
1939 German ultimatum to Lithuania
The 1939 German ultimatum to Lithuania was an oral ultimatum which Joachim von Ribbentrop, Foreign Minister of Nazi Germany, presented to Juozas Urbšys, Foreign
Minister of Lithuania on 20 March 1939. The Germans demanded that Lithuania give up the Klaipėda Region (also known as the Memel Territory) which had been
detached from Germany after World War I, or the Wehrmacht would invade Lithuania. The Lithuanians had been expecting the demand after years of rising tension
between Lithuania and Germany, increasing pro-Nazi propaganda in the region, and continued German expansion. It was issued just five days after the Nazi
occupation of Czechoslovakia. The 1924 Klaipėda Convention had guaranteed the protection of the status quo in the region, but the four signatories to that
convention did not offer any material assistance. The United Kingdom and France followed a policy of appeasement, while Italy and Japan openly supported
Germany, and Lithuania was forced to accept the ultimatum on 22 March.
</item 73>

<item 74>
77th Infantry Division (United Kingdom)
The 77th Infantry Division of the British Army was formed during the Second World War, from the re-organisation of the Devon and Cornwall County Division.
During its existence the division changed roles several times. On 20 December 1942, it became the 77th Infantry (Reserve) Division, training recruits in
infantry and armoured warfare. New recruits to the army were assigned to the 77th to complete their training.
</item 74>

<item 75>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 75>

<item 76>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 76>

<item 77>
T-28
The Soviets had 411 T-28 tanks when the Germans invaded the Soviet Union in June 1941. A large majority of these were lost during the first two months of the
invasion, many of them abandoned after mechanical breakdown. Some T-28s took part in the 1941 winter defence of Leningrad and Moscow, but after late 1941, they
were rare in Red Army service; a few were operated by enemy forces.
</item 77>

<item 78>
Strategic bombing during World War II
Strategic bombing during World War II began on 1 September 1939 when Germany invaded Poland and the Luftwaffe (German Air Force) began bombing cities and the
civilian population in Poland in an indiscriminate aerial bombardment campaign. As the war continued to expand, bombing by both the Axis and the Allies
increased significantly. The RAF began bombing Germany in March 1940. In September 1940, the Luftwaffe began targeting British cities in 'The Blitz'. After the
beginning of Operation Barbarossa in June 1941, the Luftwaffe attacked Soviet cities and infrastructure. From 1942 onward, the British bombing campaign against
Germany became less restrictive and increasingly targeted industrial sites and eventually, civilian areas. When the United States began flying bombing missions
against Germany, it reinforced these efforts and controversial firebombings were carried out against Hamburg (1943), Dresden (1945), and other German cities.
</item 78>

<item 79>
United States Army
The army provides trained forces to the combatant commanders for use as directed by the Secretary of Defense.
</item 79>

<item 80>
Wunschkonzert
The popular music show "" (Request Concert for the Wehrmacht) was broadcast on the German radio network every Sunday afternoon at 3.00 from the Great
Broadcasting Room of the Haus des Rundfunks on Masurenallee in Berlin. Its popularity was based in part on its claims to broadcast music requested by men in the
armed forces, thus uniting the armed forces and the homefront in "Volksgemeinschaft". Reich Minister Goebbels insisted that all German performers contribute to
it, and concluded that a film based on it would be even more successful.
</item 80>

<item 81>
United States Army
The United States joined World War II in December 1941 after the Japanese attack on Pearl Harbor. On the European front, U.S. Army troops formed a significant
portion of the forces that captured North Africa and Sicily, and later fought in Italy. On D-Day, June 6, 1944, and in the subsequent liberation of Europe and
defeat of Nazi Germany, millions of U.S. Army troops played a central role. In the Pacific War, U.S. Army soldiers participated alongside the United States
Marine Corps in capturing the Pacific Islands from Japanese control. Following the Axis surrenders in May (Germany) and August (Japan) of 1945, army troops were
deployed to Japan and Germany to occupy the two defeated nations. Two years after World War II, the Army Air Forces separated from the army to become the United
States Air Force in September 1947 after decades of attempting to separate. Also, in 1948, the army was desegregated by order of President Harry S. Truman.
</item 81>

<item 82>
Modern history
A series of international crises strained the League to its limits, the earliest being the invasion of Manchuria by Japan and the Abyssinian crisis of 1935/36
in which Italy invaded Abyssinia, one of the only free African nations at that time. The League tried to enforce economic sanctions upon Italy, but to no avail.
The incident highlighted French and British weakness, exemplified by their reluctance to alienate Italy and lose her as their ally. The limited actions taken by
the Western powers pushed Mussolini's Italy towards alliance with Hitler's Germany anyway. The Abyssinian war showed Hitler how weak the League was and
encouraged the remilitarization of the Rhineland in flagrant disregard of the Treaty of Versailles. This was the first in a series of provocative acts
culminating in the invasion of Poland in September 1939 and the beginning of the Second World War.
</item 82>

<item 83>
History of Germany during World War I
During World War I, the German Empire was one of the Central Powers that lost the war. It began participation in the conflict after the declaration of war
against Serbia by its ally, Austria - Hungary. German forces fought the Allies on both the eastern and western fronts, although German territory itself remained
relatively safe from widespread invasion for most of the war, except for a brief period in 1914 when East Prussia was invaded. A tight blockade imposed by the
Royal Navy caused severe food shortages in the cities, especially in the winter of 1916 -- 17, known as the Turnip Winter. At the end of the war, Germany's
defeat and widespread popular discontent triggered the German Revolution of 1918 -- 19 which overthrew the monarchy and established the Weimar Republic.
</item 83>

<item 84>
Military history of Italy during World War II
On 10 June 1940, as the French government fled to Bordeaux during the German invasion, declaring Paris an open city, Mussolini felt the conflict would soon end
and declared war on Britain and France. As he said to the Army's Chief - of - Staff, Marshal Badoglio:
</item 84>

<item 85>
America (My Country, 'Tis of Thee)
``My Country, 'Tis of Thee '', also known as`` America'', is an American patriotic song, whose lyrics were written by Samuel Francis Smith. The melody used is
the same as that of the national anthem of the United Kingdom, ``God Save the Queen '', arranged by Thomas Arne. The song served as one of the de facto national
anthems of the United States (along with songs like`` Hail, Columbia'') before the adoption of ``The Star - Spangled Banner ''as the official U.S. national
anthem in 1931.
</item 85>

<item 86>
Molotov–Ribbentrop Pact
Nazi Germany terminated the Molotov–Ribbentrop Pact at 03:15 on 22 June 1941 by launching a massive attack on the Soviet positions in eastern Poland which
marked the beginning of the invasion of the Soviet Union known as Operation Barbarossa. Stalin had ignored several warnings that Germany was likely to invade,
and ordered no 'full-scale' mobilization of forces although the mobilization was ongoing. After the launch of the invasion, the territories gained by the Soviet
Union as a result of the Molotov–Ribbentrop Pact were lost in a matter of weeks. Within six months, the Soviet military had suffered 4.3 million casualties, and
Germany had captured three million Soviet prisoners. The lucrative export of Soviet raw materials to Nazi Germany over the course of the Nazi–Soviet economic
relations (1934–41) continued uninterrupted until the outbreak of hostilities. The Soviet exports in several key areas enabled Germany to maintain its stocks of
rubber and grain from the first day of the invasion until October 1941.
</item 86>

<item 87>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 87>

<item 88>
Molotov–Ribbentrop Pact
By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to
central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states
would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could
justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition
of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled,
while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political
agreement.
</item 88>

<item 89>
Franco-Prussian War
The army was still equipped with the Dreyse needle gun of Battle of Königgrätz fame, which was by this time showing the age of its 25-year-old design. The rifle
had a range of only 600 m (2,000 ft) and lacked the rubber breech seal that permitted aimed shots. The deficiencies of the needle gun were more than compensated
for by the famous Krupp 6-pounder (3 kg) steel breech-loading cannons being issued to Prussian artillery batteries. Firing a contact-detonated shell, the Krupp
gun had a longer range and a higher rate of fire than the French bronze muzzle loading cannon, which relied on faulty time fuses.
</item 89>

<item 90>
Battle of Domstadtl
The Battle of Domstadtl, also spelled Domstadt, Czech Domašov, was a battle between Habsburg Monarchy and Kingdom of Prussia at a Moravian village Domašov nad
Bystřicí during the Third Silesian War (part of the Seven Years' War) on 30 June 1758, preceded by a minor clash at Guntramovice (Gundersdorf) on 28 June.
Austrians under the command of Major General Ernst Gideon von Laudon and Major General Joseph von Siskovits attacked and destroyed a supply convoy bound for the
Prussian army besieging Olomouc (Olmütz). The Austrian victory saved the city and the Prussian King Frederick the Great was forced to leave Moravia.
</item 90>

<item 91>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 91>

<item 92>
Germans
In 1866, the feud between Austria and Prussia finally came to a head. There were several reasons behind this war. As German nationalism grew strongly inside the
German Confederation and neither could decide on how Germany was going to be unified into a nation-state. The Austrians favoured the Greater Germany unification
but were not willing to give up any of the non-German-speaking land inside of the Austrian Empire and take second place to Prussia. The Prussians however wanted
to unify Germany as Little Germany primarily by the Kingdom of Prussia, whilst excluding Austria. In the final battle of the German war (Battle of Königgrätz)
the Prussians successfully defeated the Austrians and succeeded in creating the North German Confederation.
</item 92>

<item 93>
Anti-aircraft warfare
Initially sensors were optical and acoustic devices developed during the First World War and continued into the 1930s, but were quickly superseded by radar,
which in turn was supplemented by optronics in the 1980s. Command and control remained primitive until the late 1930s, when Britain created an integrated system
for ADGB that linked the ground-based air defence of the army's AA Command, although field-deployed air defence relied on less sophisticated arrangements. NATO
later called these arrangements an "air defence ground environment", defined as "the network of ground radar sites and command and control centres within a
specific theatre of operations which are used for the tactical control of air defence operations".
</item 93>

<item 94>
3rd Alpine Division Julia
The 3rd Alpine Division "Julia" was a World War II light Infantry division of the Italian Army, specializing in Mountain Combat. The "Alpini" that formed the
divisions are a highly decorated and elite mountain corps of the Italian Army comprising both infantry and artillery units. Today the traditions and name of the
3rd Alpine Division Julia are carried on by the Alpine Brigade Julia.
</item 94>

<item 95>
Battle of the Border
The Battle of the Border () refers to the battles that occurred in the first days of the German invasion of Poland in September, 1939. The series of battles
ended in a German victory, as Polish forces were either destroyed or forced to retreat.
</item 95>

<item 96>
Paul Bader
Paul Bader (20 July 1883 – 28 February 1971) was a "General der Artillerie" (lieutenant general) of the Wehrmacht during World War II who commanded the 2nd
Motorized Infantry Division in the invasions of Poland and France then served as a corps commander and as Military Commander in Serbia. During his time in
occupied Yugoslavia troops under his command engaged in several major anti-Partisan operations, within both the Territory of the Military Commander in Serbia
and in the Independent State of Croatia.
</item 96>

<item 97>
Canadian Armed Forces
At the end of the Second World War, Canada possessed the fourth-largest air force and fifth-largest naval surface fleet in the world, as well as the largest
volunteer army ever fielded. Conscription for overseas service was introduced only near the end of the war, and only 2,400 conscripts actually made it into
battle. Originally, Canada was thought to have had the third-largest navy in the world, but with the fall of the Soviet Union, new data based on Japanese and
Soviet sources found that to be incorrect.
</item 97>

<item 98>
Anti-aircraft warfare
After the Dambusters raid in 1943 an entirely new system was developed that was required to knock down any low-flying aircraft with a single hit. The first
attempt to produce such a system used a 50 mm gun, but this proved inaccurate and a new 55 mm gun replaced it. The system used a centralised control system
including both search and targeting radar, which calculated the aim point for the guns after considering windage and ballistics, and then sent electrical
commands to the guns, which used hydraulics to point themselves at high speeds. Operators simply fed the guns and selected the targets. This system, modern even
by today's standards, was in late development when the war ended.
</item 98>

<item 99>
Czech Republic
Czechoslovakia remained the only democracy in this part of Europe in the interwar period. However, the Czech part of Czechoslovakia was occupied by Germany in
World War II, while the Slovak region became the Slovak Republic; Czechoslovakia was liberated in 1945 by the armies of the Soviet Union and the United States.
The Czech country lost the majority of its German - speaking inhabitants after they were expelled following the war. The Communist Party of Czechoslovakia won
the 1946 elections and after the 1948 coup d'état, Czechoslovakia became a one - party communist state under Soviet influence. In 1968, increasing
dissatisfaction with the regime culminated in a reform movement known as the Prague Spring, which ended in a Soviet - led invasion. Czechoslovakia remained
occupied until the 1989 Velvet Revolution, when the communist regime collapsed and market economy was reintroduced. On 1 January 1993, Czechoslovakia peacefully
dissolved, with its constituent states becoming the independent states of the Czech Republic and Slovakia. The Czech Republic joined NATO in 1999 and the EU in
2004.
</item 99>

<item 100>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 100>
=== END ITEM id=9db112383e4666ee ===
