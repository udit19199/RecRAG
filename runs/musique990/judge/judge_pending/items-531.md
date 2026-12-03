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

=== ITEM id=0b4519178f80a200 ===
Gold sentences and facts:
Sentence 0: Cuban immigrants in the 1960s brought the Cuban sandwich, medianoche, Cuban espresso, and croquetas, all of which have grown in popularity to all Miamians, and have become symbols of the city's varied cuisine. Today, these are part of the local culture, and can be found throughout the city in window cafés, particularly outside of supermarkets and restaurants. Restaurants such as Versailles restaurant in Little Havana is a landmark eatery of Miami. Located on the Atlantic Ocean, and with a long history as a seaport, Miami is also known for its seafood, with many seafood restaurants located along the Miami River, and in and around Biscayne Bay. Miami is also the home of restaurant chains such as Burger King, Tony Roma's and Benihana.
  Fact 0.0: Cuban immigrants in the 1960s brought the Cuban sandwich to Miami.
  Fact 0.1: Cuban immigrants in the 1960s brought the medianoche to Miami.
  Fact 0.2: Cuban immigrants in the 1960s brought Cuban espresso to Miami.
  Fact 0.3: Cuban immigrants in the 1960s brought croquetas to Miami.
  Fact 0.4: The Cuban sandwich, medianoche, Cuban espresso, and croquetas have all grown in popularity to all Miamians.
  Fact 0.5: The Cuban sandwich, medianoche, Cuban espresso, and croquetas have become symbols of the city's varied cuisine.
  Fact 0.6: Today, the Cuban sandwich, medianoche, Cuban espresso, and croquetas are part of the local culture.
  Fact 0.7: Today, these foods can be found throughout the city in window cafés.
  Fact 0.8: These foods are particularly found outside of supermarkets and restaurants.
  Fact 0.9: Versailles restaurant in Little Havana is a landmark eatery of Miami.
  Fact 0.10: Miami is located on the Atlantic Ocean.
  Fact 0.11: Miami has a long history as a seaport.
  Fact 0.12: Miami is known for its seafood.
  Fact 0.13: Many seafood restaurants in Miami are located along the Miami River.
  Fact 0.14: Many seafood restaurants in Miami are located in and around Biscayne Bay.
  Fact 0.15: Miami is the home of restaurant chains such as Burger King, Tony Roma's and Benihana.
Sentence 1: As an island nation, the United Kingdom was highly dependent on imported goods. Britain required more than a million tons of imported material per week in order to be able to survive and fight. In essence, the Battle of the Atlantic was a tonnage war: the Allied struggle to supply Britain and the Axis attempt to stem the flow of merchant shipping that enabled Britain to keep fighting. From 1942 onwards, the Axis also sought to prevent the build - up of Allied supplies and equipment in the British Isles in preparation for the invasion of occupied Europe. The defeat of the U-boat threat was a pre-requisite for pushing back the Axis. The outcome of the battle was a strategic victory for the Allies -- the German blockade failed -- but at great cost: 3,500 merchant ships and 175 warships were sunk in the Atlantic for the loss of 783 U-boats (the majority being Type VII submarines) and 47 German surface warships, including 4 battleships (Scharnhorst, Bismarck, Gneisenau, and Tirpitz), 9 cruisers, 7 raiders, and 27 destroyers. Of the U-boats, 519 were sunk by British, Canadian, or other allied forces, while 175 were destroyed by American forces; 15 were destroyed by Soviets and 73 were scuttled by their crews before the end of the war for various causes.
  Fact 1.0: As an island nation, the United Kingdom was highly dependent on imported goods.
  Fact 1.1: Britain required more than a million tons of imported material per week in order to be able to survive and fight.
  Fact 1.2: The Battle of the Atlantic was a tonnage war.
  Fact 1.3: In the Battle of the Atlantic, the Allies struggled to supply Britain.
  Fact 1.4: In the Battle of the Atlantic, the Axis attempted to stem the flow of merchant shipping that enabled Britain to keep fighting.
  Fact 1.5: From 1942 onwards, the Axis sought to prevent the build-up of Allied supplies and equipment in the British Isles.
  Fact 1.6: The Axis's prevention of the Allied build-up was in preparation for the invasion of occupied Europe.
  Fact 1.7: The defeat of the U-boat threat was a pre-requisite for pushing back the Axis.
  Fact 1.8: The outcome of the Battle of the Atlantic was a strategic victory for the Allies.
  Fact 1.9: The German blockade failed.
  Fact 1.10: The Allied strategic victory in the Battle of the Atlantic came at great cost.
  Fact 1.11: 3,500 merchant ships were sunk in the Atlantic.
  Fact 1.12: 175 warships were sunk in the Atlantic.
  Fact 1.13: The Allied victory in the Battle of the Atlantic came at the loss of 783 U-boats.
  Fact 1.14: The majority of the 783 U-boats were Type VII submarines.
  Fact 1.15: The Allied victory in the Battle of the Atlantic came at the loss of 47 German surface warships.
  Fact 1.16: The 47 German surface warships included 4 battleships (Scharnhorst, Bismarck, Gneisenau, and Tirpitz).
  Fact 1.17: The 47 German surface warships included 9 cruisers.
  Fact 1.18: The 47 German surface warships included 7 raiders.
  Fact 1.19: The 47 German surface warships included 27 destroyers.
  Fact 1.20: Of the U-boats, 519 were sunk by British, Canadian, or other allied forces.
  Fact 1.21: Of the U-boats, 175 were destroyed by American forces.
  Fact 1.22: Of the U-boats, 15 were destroyed by Soviets.
  Fact 1.23: Of the U-boats, 73 were scuttled by their crews before the end of the war for various causes.
Sentence 2: WIOD (610 AM) is a talk radio-formatted radio station in Miami, Florida, owned by iHeartMedia. Its studios are located at the iHeart Broadcasting Complex in Miramar and the transmitter site is in North Bay Village next to studios and offices of FOX Television affiliate WSVN. Most of WIOD's weekday schedule is made up of nationally syndicated talk programs, including Rush Limbaugh, Sean Hannity, Glenn Beck and George Noory. A weekday morning news-talk program is hosted by Jimmy Cefalo.
  Fact 2.0: WIOD (610 AM) is a talk radio-formatted radio station in Miami, Florida.
  Fact 2.1: WIOD is owned by iHeartMedia.
  Fact 2.2: WIOD's studios are located at the iHeart Broadcasting Complex in Miramar.
  Fact 2.3: WIOD's transmitter site is in North Bay Village.
  Fact 2.4: WIOD's transmitter site is next to studios and offices of FOX Television affiliate WSVN.
  Fact 2.5: Most of WIOD's weekday schedule is made up of nationally syndicated talk programs.
  Fact 2.6: WIOD's nationally syndicated weekday talk programs include Rush Limbaugh, Sean Hannity, Glenn Beck and George Noory.
  Fact 2.7: A weekday morning news-talk program on WIOD is hosted by Jimmy Cefalo.

Retrieved items:
<item 1>
Battle of the Atlantic
Of the U-boats, 519 were sunk by British, Canadian, or other allied forces, while 175 were destroyed by American forces; 15 were destroyed by Soviets and 73
were scuttled by their crews before the end of the war for various causes.
</item 1>

<item 2>
Northern Seven Years' War
Later that summer, the Russians invaded Memel with 75,000 troops. Memel had one of the strongest fortresses in Prussia. However, after five days of artillery
bombardment the Russian army was able to storm it. The Russians then used Memel as a base to invade East Prussia and defeated a smaller Prussian force in the
fiercely contested Battle of Gross-Jägersdorf on 30 August 1757. However, it was not yet able to take Königsberg and retreated soon afterward. Still, it was a
new threat to Prussia. Not only was Frederick forced to break off his invasion of Bohemia, he was now forced to withdraw further into Prussian-controlled
territory. His defeats on the battlefield brought still more opportunist nations into the war. Sweden declared war on Prussia and invaded Pomerania with 17,000
men. Sweden felt this small army was all that was needed to occupy Pomerania and felt the Swedish army would not need to engage with the Prussians because the
Prussians were occupied on so many other fronts.
</item 2>

<item 3>
1939 German ultimatum to Lithuania
The 1939 German ultimatum to Lithuania was an oral ultimatum which Joachim von Ribbentrop, Foreign Minister of Nazi Germany, presented to Juozas Urbšys, Foreign
Minister of Lithuania on 20 March 1939. The Germans demanded that Lithuania give up the Klaipėda Region (also known as the Memel Territory) which had been
detached from Germany after World War I, or the Wehrmacht would invade Lithuania. The Lithuanians had been expecting the demand after years of rising tension
between Lithuania and Germany, increasing pro-Nazi propaganda in the region, and continued German expansion. It was issued just five days after the Nazi
occupation of Czechoslovakia. The 1924 Klaipėda Convention had guaranteed the protection of the status quo in the region, but the four signatories to that
convention did not offer any material assistance. The United Kingdom and France followed a policy of appeasement, while Italy and Japan openly supported
Germany, and Lithuania was forced to accept the ultimatum on 22 March.
</item 3>

<item 4>
Battle of Iwo Jima
The Battle of Iwo Jima (19 February -- 26 March 1945) was a major battle in which the United States Marine Corps landed on and eventually captured the island of
Iwo Jima from the Imperial Japanese Army during World War II. The American invasion, designated Operation Detachment, had the goal of capturing the entire
island, including the three Japanese - controlled airfields (including the South Field and the Central Field), to provide a staging area for attacks on the
Japanese main islands. This five - week battle comprised some of the fiercest and bloodiest fighting of the Pacific War of World War II.
</item 4>

<item 5>
German submarine U-109 (1940)
The German submarine "U-109" was a Type IXB U-boat of Nazi Germany's "Kriegsmarine" that operated during World War II. She conducted nine war-patrols, sinking
12 ships and damaging one. All but one of these successes were during the six patrols she carried out under the command of the U-boat ace, Heinrich Bleichrodt.
</item 5>

<item 6>
Pacific War
In September 1940, Japan decided to cut China's only land line to the outside world by seizing Indochina, which was controlled at the time by Vichy France.
Japanese forces broke their agreement with the Vichy administration and fighting broke out, ending in a Japanese victory. On 27 September Japan signed a
military alliance with Germany and Italy, becoming one of the three Axis Powers. In practice, there was little coordination between Japan and Germany until
1944, by which time the U.S. was deciphering their secret diplomatic correspondence.
</item 6>

<item 7>
Dwight D. Eisenhower
The Germans launched a surprise counter offensive, in the Battle of the Bulge in December 1944, which the Allies turned back in early 1945 after Eisenhower
repositioned his armies and improved weather allowed the Air Force to engage. German defenses continued to deteriorate on both the eastern front with the
Soviets and the western front with the Allies. The British wanted Berlin, but Eisenhower decided it would be a military mistake for him to attack Berlin, and
said orders to that effect would have to be explicit. The British backed down, but then wanted Eisenhower to move into Czechoslovakia for political reasons.
Washington refused to support Churchill's plan to use Eisenhower's army for political maneuvers against Moscow. The actual division of Germany followed the
lines that Roosevelt, Churchill and Stalin had previously agreed upon. The Soviet Red Army captured Berlin in a very large-scale bloody battle, and the Germans
finally surrendered on May 7, 1945.
</item 7>

<item 8>
Battle of the Sound
The naval Battle of the Sound took place on 8 November 1658 (29 October O.S.) during the Second Northern War, near the Sound or Øresund, just north of the
Danish capital, Copenhagen. Sweden had invaded Denmark and an army under Charles X of Sweden had Copenhagen itself under siege. The Dutch fleet was sent to
prevent Sweden from gaining control of both sides of the Sound and thereby controlling access to the Baltic Sea as well as of its trade.
</item 8>

<item 9>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 9>

<item 10>
Germans
In 1870, after France attacked Prussia, Prussia and its new allies in Southern Germany (among them Bavaria) were victorious in the Franco-Prussian War. It
created the German Empire in 1871 as a German nation-state, effectively excluding the multi-ethnic Austrian Habsburg monarchy and Liechtenstein. Integrating the
Austrians nevertheless remained a strong desire for many people of Germany and Austria, especially among the liberals, the social democrats and also the
Catholics who were a minority within the Protestant Germany.
</item 10>

<item 11>
States of Germany
The debate on a new delimitation of the German territory started in 1919 as part of discussions about the new constitution. Hugo Preuss, the father of the
Weimar Constitution, drafted a plan to divide the German Reich into 14 roughly equal-sized states. His proposal was turned down due to opposition of the states
and concerns of the government. Article 18 of the constitution enabled a new delimitation of the German territory but set high hurdles: Three fifth of the votes
handed in, and at least the majority of the population are necessary to decide on the alteration of territory. In fact, until 1933 there were only four changes
in the configuration of the German states: The 7 Thuringian states were merged in 1920, whereby Coburg opted for Bavaria, Pyrmont joined Prussia in 1922, and
Waldeck did so in 1929. Any later plans to break up the dominating Prussia into smaller states failed because political circumstances were not favorable to
state reforms.
</item 11>

<item 12>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 12>

<item 13>
Operation Storm
The HV was supported by the Croatian special police advancing from the Velebit Mountain, and the ARBiH located in the Bihać pocket, in the Army of the Republic
of Serb Krajina's (ARSK) rear. The battle, launched to restore Croatian control of of territory, representing 18.4% of the territory it claimed, and Bosnian
control of Western Bosnia, was the largest European land battle since the Second World War. Operation Storm commenced at dawn on 4 August 1995 and was declared
complete on the evening of 7 August, despite significant mopping-up operations against pockets of resistance lasting until 14 August.
</item 13>

<item 14>
1939 German ultimatum to Lithuania
Klaipėda (German: Memel), an important seaport in East Prussia, was detached from Germany by Article 28 of the Treaty of Versailles and was governed by the
Allies according to Article 99. France assumed administration of the region while Lithuania continued to lobby for its control, claiming that it should belong
to Lithuania as it had a significant Lithuanian population (see Lithuania Minor) and was that country's only access to the Baltic Sea. Poland also laid claim to
the territory. As the Allies were hesitant to make a decision and it seemed that the region would remain a free state much like the Free City of Danzig,
Lithuania took the initiative and organized the Klaipėda Revolt in January 1923. Soviet Russia and Germany supported the action. The region, as an autonomous
territory with its own parliament (Klaipėda Parliament), was attached to Lithuania. The region covered about 2,400 km² and had a population of approximately
140,000.During the 1920s, Lithuania and Germany maintained a relatively normal relationship as they were united by anti-Polish sentiment.
</item 14>

<item 15>
German reunification
Horst Teltschik, Kohl's foreign policy advisor, later recalled that Germany would have paid ``100 billion deutschmarks ''if the Soviets demanded it. The USSR
did not make such great demands, however, with Gorbachev stating in February 1990 that`` The Germans must decide for themselves what path they choose to
follow''. In May 1990 he repeated his remark in the context of NATO membership while meeting Bush, amazing both the Americans and Germans. This removed the last
significant roadblock to Germany being free to choose its international alignments, though Kohl made no secret that he intended for the reunified Germany to
inherit West Germany's seats in NATO and the EC.
</item 15>

<item 16>
Battle of the Atlantic
As an island nation, the United Kingdom was highly dependent on imported goods. Britain required more than a million tons of imported material per week in order
to be able to survive and fight. In essence, the Battle of the Atlantic was a tonnage war: the Allied struggle to supply Britain and the Axis attempt to stem
the flow of merchant shipping that enabled Britain to keep fighting. From 1942 onwards, the Axis also sought to prevent the build - up of Allied supplies and
equipment in the British Isles in preparation for the invasion of occupied Europe. The defeat of the U-boat threat was a pre-requisite for pushing back the
Axis. The outcome of the battle was a strategic victory for the Allies -- the German blockade failed -- but at great cost: 3,500 merchant ships and 175 warships
were sunk in the Atlantic for the loss of 783 U-boats (the majority being Type VII submarines) and 47 German surface warships, including 4 battleships
(Scharnhorst, Bismarck, Gneisenau, and Tirpitz), 9 cruisers, 7 raiders, and 27 destroyers.
</item 16>

<item 17>
Franco-Prussian War
To relieve pressure from the expected German attack into Alsace-Lorraine, Napoleon III and the French high command planned a seaborne invasion of northern
Germany as soon as war began. The French expected the invasion to divert German troops and to encourage Denmark to join in the war, with its 50,000-strong army
and the Royal Danish Navy. It was discovered that Prussia had recently built defences around the big North German ports, including coastal artillery batteries
with Krupp heavy artillery, which with a range of 4,000 yards (3,700 m), had double the range of French naval guns. The French Navy lacked the heavy guns to
engage the coastal defences and the topography of the Prussian coast made a seaborne invasion of northern Germany impossible.
</item 17>

<item 18>
Łódź Ghetto
The Łódź Ghetto or Litzmannstadt Ghetto (after the Nazi German name of Łódź) was a World War II ghetto established by the Nazi German authorities for Polish
Jews and Roma following the 1939 invasion of Poland. It was the second-largest ghetto in all of German-occupied Europe after the Warsaw Ghetto. Situated in the
city of Łódź, and originally intended as a preliminary step upon a more extensive plan of creating the "Judenfrei" province of Warthegau, the ghetto was
transformed into a major industrial centre, manufacturing war supplies for Nazi Germany and especially for the German Army. The number of people incarcerated in
it was augmented further by the Jews deported from the Third Reich territories.
</item 18>

<item 19>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 19>

<item 20>
Battle of Iwo Jima
The Battle of Iwo Jima (19 February – 26 March 1945) was a major battle in which the United States Marine Corps and Navy landed on and eventually captured the
island of Iwo Jima from the Imperial Japanese Army (IJA) during World War II. The American invasion, designated Operation Detachment, had the goal of capturing
the entire island, including the three Japanese-controlled airfields (including the South Field and the Central Field), to provide a staging area for attacks on
the Japanese main islands. This five-week battle comprised some of the fiercest and bloodiest fighting of the Pacific War of World War II.
</item 20>

<item 21>
Battle of the Border
The Battle of the Border () refers to the battles that occurred in the first days of the German invasion of Poland in September, 1939. The series of battles
ended in a German victory, as Polish forces were either destroyed or forced to retreat.
</item 21>

<item 22>
1939 German ultimatum to Lithuania
It proved to be the last territorial acquisition for Germany before World War II, producing a major downturn in Lithuania's economy and escalating pre-war
tensions for Europe as a whole.
</item 22>

<item 23>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 23>

<item 24>
History of Germany during World War I
During World War I, the German Empire was one of the Central Powers that lost the war. It began participation in the conflict after the declaration of war
against Serbia by its ally, Austria - Hungary. German forces fought the Allies on both the eastern and western fronts, although German territory itself remained
relatively safe from widespread invasion for most of the war, except for a brief period in 1914 when East Prussia was invaded. A tight blockade imposed by the
Royal Navy caused severe food shortages in the cities, especially in the winter of 1916 -- 17, known as the Turnip Winter. At the end of the war, Germany's
defeat and widespread popular discontent triggered the German Revolution of 1918 -- 19 which overthrew the monarchy and established the Weimar Republic.
</item 24>

<item 25>
Battle of Höchst
The Battle of Höchst (20 June 1622) was fought between a combined Catholic League army led by Johan Tzerclaes, Count of Tilly and Gonzalo Fernández de Córdoba
and a Protestant army commanded by Christian the Younger, Duke of Brunswick-Lüneburg, close to the town of Höchst, today a suburb of the city of Frankfurt am
Main. The result was a one-sided Catholic League victory. . The action occurred during the Thirty Years' War.
</item 25>

<item 26>
Normandy landings
The Normandy landings were the landing operations on Tuesday, 6 June 1944 of the Allied invasion of Normandy in Operation Overlord during World War II.
Codenamed Operation Neptune and often referred to as D-Day, it was the largest seaborne invasion in history. The operation began the liberation of
German-occupied France (and later western Europe) from Nazi control, and laid the foundations of the Allied victory on the Western Front.
</item 26>

<item 27>
Molotov–Ribbentrop Pact
Nazi Germany terminated the Molotov–Ribbentrop Pact at 03:15 on 22 June 1941 by launching a massive attack on the Soviet positions in eastern Poland which
marked the beginning of the invasion of the Soviet Union known as Operation Barbarossa. Stalin had ignored several warnings that Germany was likely to invade,
and ordered no 'full-scale' mobilization of forces although the mobilization was ongoing. After the launch of the invasion, the territories gained by the Soviet
Union as a result of the Molotov–Ribbentrop Pact were lost in a matter of weeks. Within six months, the Soviet military had suffered 4.3 million casualties, and
Germany had captured three million Soviet prisoners. The lucrative export of Soviet raw materials to Nazi Germany over the course of the Nazi–Soviet economic
relations (1934–41) continued uninterrupted until the outbreak of hostilities. The Soviet exports in several key areas enabled Germany to maintain its stocks of
rubber and grain from the first day of the invasion until October 1941.
</item 27>

<item 28>
Battle of the Atlantic
The Battle of the Atlantic was the longest continuous military campaign in World War II, running from 1939 to the defeat of Nazi Germany in 1945, and was a
major part of the Naval history of World War II. At its core was the Allied naval blockade of Germany, announced the day after the declaration of war, and
Germany's subsequent counter-blockade. It was at its height from mid-1940 through to the end of 1943.
</item 28>

<item 29>
Anti-aircraft warfare
From the early 1930s eight countries developed radar, these developments were sufficiently advanced by the late 1930s for development work on sound locating
acoustic devices to be generally halted, although equipment was retained. Furthermore, in Britain the volunteer Observer Corps formed in 1925 provided a network
of observation posts to report hostile aircraft flying over Britain. Initially radar was used for airspace surveillance to detect approaching hostile aircraft.
However, the German Würzburg radar was capable of providing data suitable for controlling AA guns and the British AA No 1 Mk 1 GL radar was designed to be used
on AA gun positions.
</item 29>

<item 30>
Germans
In 1866, the feud between Austria and Prussia finally came to a head. There were several reasons behind this war. As German nationalism grew strongly inside the
German Confederation and neither could decide on how Germany was going to be unified into a nation-state. The Austrians favoured the Greater Germany unification
but were not willing to give up any of the non-German-speaking land inside of the Austrian Empire and take second place to Prussia. The Prussians however wanted
to unify Germany as Little Germany primarily by the Kingdom of Prussia, whilst excluding Austria. In the final battle of the German war (Battle of Königgrätz)
the Prussians successfully defeated the Austrians and succeeded in creating the North German Confederation.
</item 30>

<item 31>
German military administration in occupied France during World War II
Military Administration in France Militärverwaltung in Frankreich Occupation de la France par l'Allemagne 1940 -- 1944 Flag Emblem German (pink) and Italian
(green) occupation zones of France: the zone occupée, the zone libre, the zone interdite, the Military Administration in Belgium and Northern France, and
annexed Alsace - Lorraine. Status Territory under German military administration Capital Paris Military Commander 1940 -- 1942 Otto von Stülpnagel 1942 -- 1944
Carl - Heinrich von Stülpnagel 1944 Karl Kitzinger Historical era World War II Second Compiègne armistice 22 June 1940 Case Anton 11 November 1942 Liberation of
Paris 25 August 1944 Preceded by Succeeded by French Third Republic Provisional Government of the French Republic
</item 31>

<item 32>
Strategic bombing during World War II
Strategic bombing during World War II began on 1 September 1939 when Germany invaded Poland and the Luftwaffe (German Air Force) began bombing cities and the
civilian population in Poland in an indiscriminate aerial bombardment campaign. As the war continued to expand, bombing by both the Axis and the Allies
increased significantly. The RAF began bombing Germany in March 1940. In September 1940, the Luftwaffe began targeting British cities in 'The Blitz'. After the
beginning of Operation Barbarossa in June 1941, the Luftwaffe attacked Soviet cities and infrastructure. From 1942 onward, the British bombing campaign against
Germany became less restrictive and increasingly targeted industrial sites and eventually, civilian areas. When the United States began flying bombing missions
against Germany, it reinforced these efforts and controversial firebombings were carried out against Hamburg (1943), Dresden (1945), and other German cities.
</item 32>

<item 33>
Dornbusch (Hiddensee)
The Dornbusch is a region of low rolling hills in the northern part of the German Baltic Sea island of Hiddensee. It consists mainly of ice age depositions,
that were left behind after the glacier thawed. It is one of three island cores of the Hiddensee responsible for the emergence of the lowland.
</item 33>

<item 34>
Franco-Prussian War
While the republican government was amenable to war reparations or ceding colonial territories in Africa or in South East Asia to Prussia, Favre on behalf of
the Government of National Defense, declared on 6 September that France would not "yield an inch of its territory nor a stone of its fortresses." The republic
then renewed the declaration of war, called for recruits in all parts of the country and pledged to drive the German troops out of France by a guerre à
outrance. Under these circumstances, the Germans had to continue the war, yet could not pin down any proper military opposition in their vicinity. As the bulk
of the remaining French armies were digging-in near Paris, the German leaders decided to put pressure upon the enemy by attacking Paris. By September 15, German
troops reached the outskirts of the fortified city. On September 19, the Germans surrounded it and erected a blockade, as already established at Metz.
</item 34>

<item 35>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 35>

<item 36>
LSV Berlin
As the tide of the war turned against Germany and Allied forces invaded the country, most military football sides were disbanded. "LSV Berlin" was lost in
September 1944, before the start of the 1944–45 season, its place in the Oberliga being taken by "SG OrPo Berlin".
</item 36>

<item 37>
Battle of the Dalmatian Channels
The Battle of the Dalmatian Channels was a three-day confrontation between three tactical groups of Yugoslav Navy ships and coastal artillery, and a detachment
of naval commandos of the Croatian Navy fought on 14–16 November 1991 during the Croatian War of Independence. On 14 November, the commandos torpedoed the
"Mirna"-class patrol boat PČ-176 "Mukos" close to the island of Brač in the Split Channel of the Adriatic Sea, prompting a Yugoslav naval bombardment of Brač
and Šolta Island the same day. The drifting "Mukos" was salvaged by Croatian civilian boats and was beached at Nečujam bay.
</item 37>

<item 38>
Battle of Dunkirk
The Battle of Dunkirk was a military operation that took place in Dunkirk (Dunkerque), France, during the Second World War. The battle was fought between the
Allies and Nazi Germany. As part of the Battle of France on the Western Front, the Battle of Dunkirk was the defence and evacuation to Britain of British and
other Allied forces in Europe from 26 May to 4 June 1940.
</item 38>

<item 39>
Rhine
The Romans kept eight legions in five bases along the Rhine. The actual number of legions present at any base or in all, depended on whether a state or threat
of war existed. Between about AD 14 and 180, the assignment of legions was as follows: for the army of Germania Inferior, two legions at Vetera (Xanten), I
Germanica and XX Valeria (Pannonian troops); two legions at oppidum Ubiorum ("town of the Ubii"), which was renamed to Colonia Agrippina, descending to Cologne,
V Alaudae, a Celtic legion recruited from Gallia Narbonensis and XXI, possibly a Galatian legion from the other side of the empire.
</item 39>

<item 40>
German reunification
The German reunification (German: Deutsche Wiedervereinigung) was the process in 1990 in which the German Democratic Republic (GDR (German: DDR) / East Germany)
became part of the Federal Republic of Germany (FRG (German: BRD) / West Germany) to form the reunited nation of Germany, and when Berlin reunited into a single
city, as provided by its then Grundgesetz constitution Article 23. The end of the unification process is officially referred to as German unity (German:
Deutsche Einheit), celebrated on 3 October (German Unity Day) (German: Tag der deutschen Einheit). Following German reunification, Berlin was once again
designated as the capital of united Germany.
</item 40>

<item 41>
Maintal-Dörnigheim
Dörnigheim is the biggest district of the town of Maintal in Hesse, Germany. It is situated on the right, or northern, bank of the Main river.
</item 41>

<item 42>
German submarine U-751
German submarine "U-751" was a Type VIIC U-boat built for Nazi Germany's "Kriegsmarine" for service during World War II. Built as yard number 134 of the
Kriegsmarinewerft shipyard in Wilhelmshaven, she was commissioned on 31 January 1941. She served with 7th U-boat Flotilla until 1 June as a training boat, and
as an operational boat until 17 July 1942, under the command of "Korvettenkapitän" Gerhard Bigalk. "U-751" served in seven patrols with the 7th U-boat Flotilla,
sinking the escort carrier . The U-boat was attacked with depth charges from aircraft on 17 July 1942 and sank with the loss of all 48 crew members.
</item 42>

<item 43>
Battle of Frankfurt
The Battle of Frankfurt was a four-day struggle for control of Frankfurt am Main during World War II. The 5th Infantry Division conducted the main attack while
the 6th Armored Division provided support. The city was defended by the LXXX Corps of the Seventh Army.
</item 43>

<item 44>
Battle of the Bay of Biscay
The Battle of the Bay of Biscay was a naval action that took place on 28 December 1943 during World War II as part of the Atlantic campaign. The battle took
place in the Bay of Biscay between two light cruisers of the British Royal Navy, and a destroyer and a torpedo boat flotilla of the German Kriegsmarine hoping
to intercept and escort a blockade runner. The battle was fought as part of the Allied Operation Stonewall which was to intercept German blockade runners off
the west coast of France. In the confused action that followed the two British cruisers HMS "Enterprise" and HMS "Glasgow" respectively sank "T26", together
with her sister ship "T25" and the destroyer "Z27".
</item 44>

<item 45>
1939 German ultimatum to Lithuania
In January 1928, after long and difficult negotiations, Germany and Lithuania signed a border treaty, which left Klaipėda on the Lithuanian side. However,
tensions began rising in the 1930s after the Weimar Republic was replaced with Nazi Germany. An especially tense period came in February 1934 when the
Lithuanian government arrested dozens of pro-Nazi activists. In response to these arrests and trials, Germany declared a boycott of Lithuanian agricultural
imports. The boycott caused an economic crisis in Suvalkija (southern Lithuania), where farmers organized violent protests. However, after the plebiscite in
Saar most of the pro-Nazi prisoners received amnesty. In the wake of the amnesties, Lithuanian prestige suffered both abroad and in Klaipėda, allowing Germany
to strengthen its influence in the region.
</item 45>

<item 46>
Battle of Domstadtl
The Battle of Domstadtl, also spelled Domstadt, Czech Domašov, was a battle between Habsburg Monarchy and Kingdom of Prussia at a Moravian village Domašov nad
Bystřicí during the Third Silesian War (part of the Seven Years' War) on 30 June 1758, preceded by a minor clash at Guntramovice (Gundersdorf) on 28 June.
Austrians under the command of Major General Ernst Gideon von Laudon and Major General Joseph von Siskovits attacked and destroyed a supply convoy bound for the
Prussian army besieging Olomouc (Olmütz). The Austrian victory saved the city and the Prussian King Frederick the Great was forced to leave Moravia.
</item 46>

<item 47>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 47>

<item 48>
Wunschkonzert
The popular music show "" (Request Concert for the Wehrmacht) was broadcast on the German radio network every Sunday afternoon at 3.00 from the Great
Broadcasting Room of the Haus des Rundfunks on Masurenallee in Berlin. Its popularity was based in part on its claims to broadcast music requested by men in the
armed forces, thus uniting the armed forces and the homefront in "Volksgemeinschaft". Reich Minister Goebbels insisted that all German performers contribute to
it, and concluded that a film based on it would be even more successful.
</item 48>

<item 49>
German submarine U-326
German submarine "U-326" was a Type VIIC/41 U-boat of Nazi Germany's "Kriegsmarine" during World War II. While she carried out one patrol U-326 failed to sink
or damage any ships. The boat was sunk in May 1945 in the Bay of Biscay by an American aircraft.
</item 49>

<item 50>
Military history of Italy during World War II
On 10 June 1940, as the French government fled to Bordeaux during the German invasion, declaring Paris an open city, Mussolini felt the conflict would soon end
and declared war on Britain and France. As he said to the Army's Chief - of - Staff, Marshal Badoglio:
</item 50>
=== END ITEM id=0b4519178f80a200 ===
