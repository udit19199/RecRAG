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

=== ITEM id=83db181a73200f53 ===
Gold sentences and facts:
Sentence 0: The leader of the Solidarity movement, Lech Wałęsa, won the first round. However, he did not earn over 50% of the vote, which led to a runoff election. Wałęsa faced Polish - Canadian businessman Stanisław Tymiński in the second round, defeating him easily.
  Fact 0.0: Lech Wałęsa, leader of the Solidarity movement, won the first round.
  Fact 0.1: Lech Wałęsa did not earn over 50% of the vote.
  Fact 0.2: Lech Wałęsa's failure to earn over 50% of the vote led to a runoff election.
  Fact 0.3: Lech Wałęsa faced Polish-Canadian businessman Stanisław Tymiński in the second round.
  Fact 0.4: Lech Wałęsa defeated Stanisław Tymiński easily in the second round.
Sentence 1: The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will not be asked whether he told the truth".
  Fact 1.0: The Gleiwitz incident was part of a larger operation carried out by Abwehr and SS forces.
  Fact 1.1: Other orchestrated incidents were conducted along the Polish-German border at the same time as the Gleiwitz attack.
  Fact 1.2: The other orchestrated incidents included a house burning in the Polish Corridor and spurious propaganda.
  Fact 1.3: The project was called Operation Himmler.
  Fact 1.4: Operation Himmler comprised incidents giving the appearance of Polish aggression against Germany.
  Fact 1.5: German newspapers and politicians, including Adolf Hitler, had made accusations against Polish authorities for months before the 1939 invasion.
  Fact 1.6: The accusations were that Polish authorities organised or tolerated violent ethnic cleansing of ethnic Germans living in Poland.
  Fact 1.7: On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White), the invasion of Poland.
  Fact 1.8: The invasion of Poland precipitated World War II in Europe.
  Fact 1.9: Hitler cited the border incidents in a speech in the Reichstag on 1 September 1939.
  Fact 1.10: Hitler said three of the border incidents were very serious.
  Fact 1.11: Hitler cited the border incidents as justification for his invasion of Poland.
  Fact 1.12: On 22 August, Hitler told his generals, "I will provide a propagandistic casus belli."
  Fact 1.13: Hitler told his generals on 22 August, "Its credibility doesn't matter."
  Fact 1.14: Hitler told his generals on 22 August, "The victor will not be asked whether he told the truth."

Retrieved items:
<item 1>
German military administration in occupied France during World War II
Military Administration in France Militärverwaltung in Frankreich Occupation de la France par l'Allemagne 1940 -- 1944 Flag Emblem German (pink) and Italian
(green) occupation zones of France: the zone occupée, the zone libre, the zone interdite, the Military Administration in Belgium and Northern France, and
annexed Alsace - Lorraine. Status Territory under German military administration Capital Paris Military Commander 1940 -- 1942 Otto von Stülpnagel 1942 -- 1944
Carl - Heinrich von Stülpnagel 1944 Karl Kitzinger Historical era World War II Second Compiègne armistice 22 June 1940 Case Anton 11 November 1942 Liberation of
Paris 25 August 1944 Preceded by Succeeded by French Third Republic Provisional Government of the French Republic
</item 1>

<item 2>
United States declaration of war on Germany (1917)
On April 2, 1917, President Woodrow Wilson asked a special joint session of the United States Congress for a declaration of war against the German Empire.
Congress responded with the declaration on April 6.
</item 2>

<item 3>
German reunification
Horst Teltschik, Kohl's foreign policy advisor, later recalled that Germany would have paid ``100 billion deutschmarks ''if the Soviets demanded it. The USSR
did not make such great demands, however, with Gorbachev stating in February 1990 that`` The Germans must decide for themselves what path they choose to
follow''. In May 1990 he repeated his remark in the context of NATO membership while meeting Bush, amazing both the Americans and Germans. This removed the last
significant roadblock to Germany being free to choose its international alignments, though Kohl made no secret that he intended for the reunified Germany to
inherit West Germany's seats in NATO and the EC.
</item 3>

<item 4>
Hans Modrow
Hans Modrow (; born 27 January 1928) is a German left-wing politician, best known as the last communist premier of East Germany and the country's "de facto"
leader from 1989 to 1990. He was convicted of electoral fraud by the Dresden District Court in 1995. He is currently the honorary Chairman of the Left Party.
</item 4>

<item 5>
States of Germany
The Basic Law of the Federal Republic of Germany, the federal constitution, stipulates that the structure of each Federal State's government must "conform to
the principles of republican, democratic, and social government, based on the rule of law" (Article 28). Most of the states are governed by a cabinet led by a
Ministerpräsident (Minister-President), together with a unicameral legislative body known as the Landtag (State Diet). The states are parliamentary republics
and the relationship between their legislative and executive branches mirrors that of the federal system: the legislatures are popularly elected for four or
five years (depending on the state), and the Minister-President is then chosen by a majority vote among the Landtag's members. The Minister-President appoints a
cabinet to run the state's agencies and to carry out the executive duties of the state's government.
</item 5>

<item 6>
States of Germany
Federalism has a long tradition in German history. The Holy Roman Empire comprised many petty states numbering more than 300 around 1796. The number of
territories was greatly reduced during the Napoleonic Wars (1796–1814). After the Congress of Vienna (1815), 39 states formed the German Confederation. The
Confederation was dissolved after the Austro-Prussian War and replaced by a North German Federation under Prussian hegemony; this war left Prussia dominant in
Germany, and German nationalism would compel the remaining independent states to ally with Prussia in the Franco-Prussian War of 1870–71, and then to accede to
the crowning of King Wilhelm of Prussia as German Emperor. The new German Empire included 25 states (three of them, Hanseatic cities) and the imperial territory
of Alsace-Lorraine. The empire was dominated by Prussia, which controlled 65% of the territory and 62% of the population. After the territorial losses of the
Treaty of Versailles, the remaining states continued as republics of a new German federation.
</item 6>

<item 7>
East Germany–West Germany football rivalry
On national team level West Germany played its first post-war international on 22 November 1950 against Switzerland in Stuttgart, while East Germany played
their first game against Poland on 21 September 1952 in Warsaw and its 293rd and last on 12 September 1990 against Belgium in Brussels. The two sides met just
once on senior national team level, on 22 June 1974, in a group game of the 1974 FIFA World Cup, held in West Germany. The game in Hamburg, in front of 62,000,
was won 1 -- 0 by the guest team courtesy to a goal by Jürgen Sparwasser. East Germany finished the tournament in sixth place while West Germany won the FIFA
World Cup. For the East it was the only participation while the West won the 1954 and 1990 editions as well. The two countries never met again at this level
despite West Germany frequently requesting a rematch but the East declining, despite strong interest from East German players, coaches and fans.
</item 7>

<item 8>
Germans
In 1870, after France attacked Prussia, Prussia and its new allies in Southern Germany (among them Bavaria) were victorious in the Franco-Prussian War. It
created the German Empire in 1871 as a German nation-state, effectively excluding the multi-ethnic Austrian Habsburg monarchy and Liechtenstein. Integrating the
Austrians nevertheless remained a strong desire for many people of Germany and Austria, especially among the liberals, the social democrats and also the
Catholics who were a minority within the Protestant Germany.
</item 8>

<item 9>
Günter Voigt
Günter Voigt (born January 2, 1933), is a military scientist and retired major general, whose last assignment was as Deputy Commander in Chief and Chief of
Staff of the Air Forces of the National People's Army in the former East Germany.
</item 9>

<item 10>
Germans
In 1866, the feud between Austria and Prussia finally came to a head. There were several reasons behind this war. As German nationalism grew strongly inside the
German Confederation and neither could decide on how Germany was going to be unified into a nation-state. The Austrians favoured the Greater Germany unification
but were not willing to give up any of the non-German-speaking land inside of the Austrian Empire and take second place to Prussia. The Prussians however wanted
to unify Germany as Little Germany primarily by the Kingdom of Prussia, whilst excluding Austria. In the final battle of the German war (Battle of Königgrätz)
the Prussians successfully defeated the Austrians and succeeded in creating the North German Confederation.
</item 10>

<item 11>
Germany
The German government sees development policy as a joint responsibility of the international community. It was the world's third biggest aid donor in 2009 after
the United States and France.In 1999, Chancellor Gerhard Schröder's government defined a new basis for German foreign policy by taking part in the NATO
decisions surrounding the Kosovo War and by sending German troops into combat for the first time since 1945. The governments of Germany and the United States
are close political allies. Cultural ties and economic interests have crafted a bond between the two countries resulting in Atlanticism.
</item 11>

<item 12>
Germans
By the 1860s the Kingdom of Prussia and the Austrian Empire were the two most powerful nations dominated by German-speaking elites. Both sought to expand their
influence and territory. The Austrian Empire – like the Holy Roman Empire – was a multi-ethnic state, but German-speaking people there did not have an absolute
numerical majority; the creation of the Austro-Hungarian Empire was one result of the growing nationalism of other ethnicities especially the Hungarians.
Prussia under Otto von Bismarck would ride on the coat-tails of nationalism to unite all of modern-day Germany. The German Empire ("Second Reich") was created
in 1871 following the proclamation of Wilhelm I as head of a union of German-speaking states, while disregarding millions of its non-German subjects who desired
self-determination from German rule.
</item 12>

<item 13>
East Germany–West Germany football rivalry
With the German reunification a special game between the two former countries was planned for 21 November 1990 in Leipzig but was cancelled after a fatal
shooting of a supporter at a game between FC Sachsen Leipzig and FC Berlin by the police on 3 November. West and East Germany had been drawn against each other
for the qualifying of the 1992 UEFA European Football Championship but the latter was withdrawn because of the German reunification.
</item 13>

<item 14>
German revolutions of 1848–49
In 1848, Austria was the predominant German state. It was considered the successor to the Holy Roman Empire, which had been dissolved by Napoleon in 1806, and
was not resurrected by the Congress of Vienna in 1815.  German Austrian chancellor Klemens von Metternich had dominated Austrian politics from 1815 until 1848.
</item 14>

<item 15>
Angela Merkel
Merkel was born in Hamburg in then-West Germany and moved to East Germany as an infant when her father, a Lutheran clergyman, received a pastorate in Perleberg.
She obtained a doctorate in quantum chemistry in 1986 and worked as a research scientist until 1989. Merkel entered politics in the wake of the Revolutions of
1989, and briefly served as a deputy spokesperson for the first democratically elected East German Government headed by Lothar de Maizière in 1990. Following
German reunification in 1990, Merkel was elected to the Bundestag for the state of Mecklenburg-Vorpommern, and has been reelected ever since. As the protégée of
Chancellor Helmut Kohl, Merkel was appointed as the Federal Minister for Women and Youth in Kohl's government in 1991, and became the Federal Minister for the
Environment, Nature Conservation and Nuclear Safety in 1994. After her party lost the federal election in 1998, Merkel was elected Secretary-General of the CDU
before becoming the party's first female leader two years later in the aftermath of a donations scandal that toppled Wolfgang Schäuble.
</item 15>

<item 16>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
</item 16>

<item 17>
Rolf Jähnichen
Rolf Jähnichen joined the Christian Democratic Union (East Germany) in 1981. (Unlike its west German counterpart, the East German CDU, as part of the country's
National Front alliance was effectively controlled by the country's ruling SED party.) Between 1984 and 1989 Jähnichen was a member of the local council in his
hometown of , on the edge of Leipzig. Between 1989 and 1990 he was a member of the CDU party executive.
</item 17>

<item 18>
Namibia
The Namibian Constitution adopted in February 1990 incorporated protection for human rights, compensation for state expropriations of private property, an
independent judiciary and an executive presidency (the constituent assembly became the national assembly). The country officially became independent on 21 March
1990. Sam Nujoma was sworn in as the first President of Namibia watched by Nelson Mandela (who had been released from prison the previous month) and
representatives from 147 countries, including 20 heads of state. Walvis Bay was ceded to Namibia in 1994 upon the end of Apartheid in South Africa.[citation
needed]
</item 18>

<item 19>
Konrad Adenauer
Konrad Hermann Joseph Adenauer (German: (ˈkɔnʁaːt ˈhɛɐ̯man ˈjoːzəf ˈaːdəˌnaʊ̯ɐ) (listen); 5 January 1876 -- 19 April 1967) was a German statesman who served as
the first Chancellor of the Federal Republic of Germany (West Germany) from 1949 to 1963. He led his country from the ruins of World War II to a productive and
prosperous nation that forged close relations with France, the United Kingdom and the United States. During his years in power West Germany achieved democracy,
stability, international respect and economic prosperity (``Wirtschaftswunder '', German for`` economic miracle''). He was the first leader of the Christian
Democratic Union (CDU), a Christian Democratic party that under his leadership became one of the most influential parties in the country.
</item 19>

<item 20>
Molotov–Ribbentrop Pact
Nazi Germany terminated the Molotov–Ribbentrop Pact at 03:15 on 22 June 1941 by launching a massive attack on the Soviet positions in eastern Poland which
marked the beginning of the invasion of the Soviet Union known as Operation Barbarossa. Stalin had ignored several warnings that Germany was likely to invade,
and ordered no 'full-scale' mobilization of forces although the mobilization was ongoing. After the launch of the invasion, the territories gained by the Soviet
Union as a result of the Molotov–Ribbentrop Pact were lost in a matter of weeks. Within six months, the Soviet military had suffered 4.3 million casualties, and
Germany had captured three million Soviet prisoners. The lucrative export of Soviet raw materials to Nazi Germany over the course of the Nazi–Soviet economic
relations (1934–41) continued uninterrupted until the outbreak of hostilities. The Soviet exports in several key areas enabled Germany to maintain its stocks of
rubber and grain from the first day of the invasion until October 1941.
</item 20>

<item 21>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 21>

<item 22>
Dwight D. Eisenhower
The Germans launched a surprise counter offensive, in the Battle of the Bulge in December 1944, which the Allies turned back in early 1945 after Eisenhower
repositioned his armies and improved weather allowed the Air Force to engage. German defenses continued to deteriorate on both the eastern front with the
Soviets and the western front with the Allies. The British wanted Berlin, but Eisenhower decided it would be a military mistake for him to attack Berlin, and
said orders to that effect would have to be explicit. The British backed down, but then wanted Eisenhower to move into Czechoslovakia for political reasons.
Washington refused to support Churchill's plan to use Eisenhower's army for political maneuvers against Moscow. The actual division of Germany followed the
lines that Roosevelt, Churchill and Stalin had previously agreed upon. The Soviet Red Army captured Berlin in a very large-scale bloody battle, and the Germans
finally surrendered on May 7, 1945.
</item 22>

<item 23>
History of Germany (1945–1990)
The Cold War divided Germany between the Allies in the west and Soviets in the east. Germans had little voice in government until 1949 when two states emerged:
</item 23>

<item 24>
1939 German ultimatum to Lithuania
It proved to be the last territorial acquisition for Germany before World War II, producing a major downturn in Lithuania's economy and escalating pre-war
tensions for Europe as a whole.
</item 24>

<item 25>
Germany
Germany has a network of 227 diplomatic missions abroad and maintains relations with more than 190 countries. As of 2011, Germany is the largest contributor to
the budget of the European Union (providing 20%) and the third largest contributor to the UN (providing 8%). Germany is a member of NATO, the OECD, the G8, the
G20, the World Bank and the IMF. It has played an influential role in the European Union since its inception and has maintained a strong alliance with France
and all neighbouring countries since 1990. Germany promotes the creation of a more unified European political, economic and security apparatus.The development
policy of Germany is an independent area of foreign policy. It is formulated by the Federal Ministry for Economic Cooperation and Development and carried out by
the implementing organisations. The German government sees development policy as a joint responsibility of the international community.
</item 25>

<item 26>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 26>

<item 27>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 27>

<item 28>
Sigmar Gabriel
Sigmar Hartmut Gabriel (born 12 September 1959) is a German politician who was Minister for Foreign Affairs from 2017 to 2018 and Vice-Chancellor of Germany
from 2013 to 2018. He was Leader of the Social Democratic Party of Germany (SPD) from 2009 to 2017, which made him the party's longest-serving leader since
Willy Brandt. He was the Federal Minister of the Environment from 2005 to 2009 and the Federal Minister for Economic Affairs and Energy from 2013 to 2017. From
1999 to 2003 Gabriel was Prime Minister of Lower Saxony.
</item 28>

<item 29>
Karl Schiller
Karl August Fritz Schiller (24 April 1911 – 26 December 1994) was a German economist and politician of the Social Democratic Party (SPD). From 1966 to 1972, he
was Federal Minister of Economic Affairs and from 1971 to 1972 Federal Minister of Finance. He was the inventor of the "magic square", depicting Economic
equilibrium, and of the "Concerted activity" ("") to reflate the German market. He is thus seen as one of the most influential German economists beside Ludwig
Erhard.
</item 29>

<item 30>
Military history of the United States during World War II
On 11 December 1941, Adolf Hitler and Nazi Germany declared war against the United States, the same day that the United States declared war on Germany and
Italy.
</item 30>

<item 31>
Southern Europe
The Nazi regime under Adolf Hitler came to power in 1933, and along with Mussolini's Italy sought to gain control of the continent by the Second World War.
Following the Allied victory in the Second World War, Europe was divided by the Iron Curtain. The countries in Southeastern Europe were dominated by the Soviet
Union and became communist states. The major non-communist Southern European countries joined a US-led military alliance (NATO) and formed the European Economic
Community amongst themselves. The countries in the Soviet sphere of influence joined the military alliance known as the Warsaw Pact and the economic bloc called
Comecon. Yugoslavia was neutal.
</item 31>

<item 32>
Czech Republic
Czechoslovakia remained the only democracy in this part of Europe in the interwar period. However, the Czech part of Czechoslovakia was occupied by Germany in
World War II, while the Slovak region became the Slovak Republic; Czechoslovakia was liberated in 1945 by the armies of the Soviet Union and the United States.
The Czech country lost the majority of its German - speaking inhabitants after they were expelled following the war. The Communist Party of Czechoslovakia won
the 1946 elections and after the 1948 coup d'état, Czechoslovakia became a one - party communist state under Soviet influence. In 1968, increasing
dissatisfaction with the regime culminated in a reform movement known as the Prague Spring, which ended in a Soviet - led invasion. Czechoslovakia remained
occupied until the 1989 Velvet Revolution, when the communist regime collapsed and market economy was reintroduced. On 1 January 1993, Czechoslovakia peacefully
dissolved, with its constituent states becoming the independent states of the Czech Republic and Slovakia. The Czech Republic joined NATO in 1999 and the EU in
2004.
</item 32>

<item 33>
Helmut Schmidt University
The Helmut Schmidt University (), located in Hamburg, Germany, is a German military educational establishment that was founded in 1973 at the initiative of the
then-Federal Minister of Defence, Helmut Schmidt. Originally known as the "University of the Bundeswehr Hamburg" ("Universität der Bundeswehr"), its complete
official name today is "Helmut-Schmidt-Universität/Universität der Bundeswehr Hamburg". Teaching first started in Autumn of 1973. It is one of two universities
that were established by the Bundeswehr to train and educate its future and existing officers.
</item 33>

<item 34>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 34>

<item 35>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 35>

<item 36>
History of Germany during World War I
During World War I, the German Empire was one of the Central Powers that lost the war. It began participation in the conflict after the declaration of war
against Serbia by its ally, Austria - Hungary. German forces fought the Allies on both the eastern and western fronts, although German territory itself remained
relatively safe from widespread invasion for most of the war, except for a brief period in 1914 when East Prussia was invaded. A tight blockade imposed by the
Royal Navy caused severe food shortages in the cities, especially in the winter of 1916 -- 17, known as the Turnip Winter. At the end of the war, Germany's
defeat and widespread popular discontent triggered the German Revolution of 1918 -- 19 which overthrew the monarchy and established the Weimar Republic.
</item 36>

<item 37>
Molotov–Ribbentrop Pact
[b] Imports of Soviet goods to Germany fell to 223 million Reichsmarks in 1934 as the more isolationist Stalinist regime asserted power and the abandonment of
post–World War I Treaty of Versailles military controls decreased Germany's reliance on Soviet imports.[clarification needed]
</item 37>

<item 38>
Germans
Since the 2006 FIFA World Cup, the internal and external evaluation of Germany's national image has changed. In the annual Nation Brands Index global survey,
Germany became significantly and repeatedly more highly ranked after the tournament. People in 20 different states assessed the country's reputation in terms of
culture, politics, exports, its people and its attractiveness to tourists, immigrants and investments. Germany has been named the world's second most valued
nation among 50 countries in 2010. Another global opinion poll, for the BBC, revealed that Germany is recognised for the most positive influence in the world in
2010. A majority of 59% have a positive view of the country, while 14% have a negative view.
</item 38>

<item 39>
Potsdam Conference
The Potsdam Conference (German: Potsdamer Konferenz) was held at Cecilienhof, the home of Crown Prince Wilhelm, in Potsdam, occupied Germany, from 17 July to 2
August 1945. (In some older documents it is also referred to as the Berlin Conference of the Three Heads of Government of the USSR, USA and UK.) Participants
were the Soviet Union, the United Kingdom, and the United States. The three powers were represented by Communist Party General Secretary Joseph Stalin, Prime
Ministers Winston Churchill and, later, Clement Attlee, and President Harry S. Truman.
</item 39>

<item 40>
Heinz-Josef Große
Heinz-Josef Große was a 34-year-old East German (GDR) construction worker who was shot and killed on 29 March 1982 by GDR border guards on the Inner German
border at Schifflersgrund, near Bad Sooden-Allendorf.
</item 40>

<item 41>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 41>

<item 42>
States of Germany
The debate on a new delimitation of the German territory started in 1919 as part of discussions about the new constitution. Hugo Preuss, the father of the
Weimar Constitution, drafted a plan to divide the German Reich into 14 roughly equal-sized states. His proposal was turned down due to opposition of the states
and concerns of the government. Article 18 of the constitution enabled a new delimitation of the German territory but set high hurdles: Three fifth of the votes
handed in, and at least the majority of the population are necessary to decide on the alteration of territory. In fact, until 1933 there were only four changes
in the configuration of the German states: The 7 Thuringian states were merged in 1920, whereby Coburg opted for Bavaria, Pyrmont joined Prussia in 1922, and
Waldeck did so in 1929. Any later plans to break up the dominating Prussia into smaller states failed because political circumstances were not favorable to
state reforms.
</item 42>

<item 43>
German reunification
The German reunification (German: Deutsche Wiedervereinigung) was the process in 1990 in which the German Democratic Republic (GDR (German: DDR) / East Germany)
became part of the Federal Republic of Germany (FRG (German: BRD) / West Germany) to form the reunited nation of Germany, and when Berlin reunited into a single
city, as provided by its then Grundgesetz constitution Article 23. The end of the unification process is officially referred to as German unity (German:
Deutsche Einheit), celebrated on 3 October (German Unity Day) (German: Tag der deutschen Einheit). Following German reunification, Berlin was once again
designated as the capital of united Germany.
</item 43>

<item 44>
1939 German ultimatum to Lithuania
The 1939 German ultimatum to Lithuania was an oral ultimatum which Joachim von Ribbentrop, Foreign Minister of Nazi Germany, presented to Juozas Urbšys, Foreign
Minister of Lithuania on 20 March 1939. The Germans demanded that Lithuania give up the Klaipėda Region (also known as the Memel Territory) which had been
detached from Germany after World War I, or the Wehrmacht would invade Lithuania. The Lithuanians had been expecting the demand after years of rising tension
between Lithuania and Germany, increasing pro-Nazi propaganda in the region, and continued German expansion. It was issued just five days after the Nazi
occupation of Czechoslovakia. The 1924 Klaipėda Convention had guaranteed the protection of the status quo in the region, but the four signatories to that
convention did not offer any material assistance. The United Kingdom and France followed a policy of appeasement, while Italy and Japan openly supported
Germany, and Lithuania was forced to accept the ultimatum on 22 March.
</item 44>

<item 45>
States of Germany
These states were gradually de facto abolished and reduced to provinces under the Nazi regime via the Gleichschaltung process, as the states administratively
were largely superseded by the Nazi Gau system.
</item 45>

<item 46>
Germany and the United Nations
Both Germanys were admitted as full members of the United Nations (UN) on 18 September 1973. The two countries eventually merged on 3 October 1990, signifying
an end of the Cold war era. Today, Germany is the third largest contributor to the UN budget, after the United States and Japan, with 190 million US dollars, or
roughly 8% of the UN budget for the 2010 - 11 biennial budget.
</item 46>

<item 47>
1939 German ultimatum to Lithuania
In January 1928, after long and difficult negotiations, Germany and Lithuania signed a border treaty, which left Klaipėda on the Lithuanian side. However,
tensions began rising in the 1930s after the Weimar Republic was replaced with Nazi Germany. An especially tense period came in February 1934 when the
Lithuanian government arrested dozens of pro-Nazi activists. In response to these arrests and trials, Germany declared a boycott of Lithuanian agricultural
imports. The boycott caused an economic crisis in Suvalkija (southern Lithuania), where farmers organized violent protests. However, after the plebiscite in
Saar most of the pro-Nazi prisoners received amnesty. In the wake of the amnesties, Lithuanian prestige suffered both abroad and in Klaipėda, allowing Germany
to strengthen its influence in the region.
</item 47>

<item 48>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 48>

<item 49>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 49>

<item 50>
2014 FIFA World Cup
In the final, Germany defeated Argentina 1 -- 0 to win the tournament and secure the country's fourth world title, the first after the German reunification in
1990, when as West Germany they also beat Argentina in the World Cup final. Germany became the first European team to win a World Cup staged in the Americas,
and this result marked the third consecutive title won by a European team, after Italy in 2006 and Spain in 2010.
</item 50>
=== END ITEM id=83db181a73200f53 ===

=== ITEM id=ef88bd1ad21eb626 ===
Gold sentences and facts:
Sentence 0: Maze Hill is an area in Greenwich and Blackheath, in south-east London, lying to the east of Greenwich Park, and west of the Westcombe Park area of Blackheath. It is part of the Royal Borough of Greenwich, and takes its name from the main thoroughfare, Maze Hill. It gives its name to Maze Hill railway station.
  Fact 0.0: Maze Hill is an area in Greenwich and Blackheath, in south-east London.
  Fact 0.1: Maze Hill lies to the east of Greenwich Park.
  Fact 0.2: Maze Hill lies west of the Westcombe Park area of Blackheath.
  Fact 0.3: Maze Hill is part of the Royal Borough of Greenwich.
  Fact 0.4: Maze Hill takes its name from the main thoroughfare, Maze Hill.
  Fact 0.5: Maze Hill gives its name to Maze Hill railway station.
Sentence 1: Mycenae House is a community centre housed in a former convent building adjacent to the Georgian villa, Woodlands House, in Mycenae Road, in the Westcombe Park area of Greenwich, London.
  Fact 1.0: Mycenae House is a community centre.
  Fact 1.1: Mycenae House is housed in a former convent building.
  Fact 1.2: The former convent building is adjacent to the Georgian villa, Woodlands House.
  Fact 1.3: Mycenae House is on Mycenae Road.
  Fact 1.4: Mycenae House is in the Westcombe Park area of Greenwich, London.

Retrieved items:
<item 1>
Murtino
Murtino is a village of Macedonia that lies on the border between the Strumica Municipality and the Bosilovo Municipality, with a majority of its area in the
Strumica Municipality. Its FIPS code was MK68.
</item 1>

<item 2>
Mycenae House
Mycenae House is a community centre housed in a former convent building adjacent to the Georgian villa, Woodlands House, in Mycenae Road, in the Westcombe Park
area of Greenwich, London.
</item 2>

<item 3>
Greece
Greece is strategically located at the crossroads of Europe, Asia, and Africa. Situated on the southern tip of the Balkan peninsula, it shares land borders with
Albania to the northwest, the Republic of Macedonia and Bulgaria to the north and Turkey to the northeast. Greece consists of nine geographic regions:
Macedonia, Central Greece, the Peloponnese, Thessaly, Epirus, the Aegean Islands (including the Dodecanese and Cyclades), Thrace, Crete, and the Ionian Islands.
The Aegean Sea lies to the east of the mainland, the Ionian Sea to the west, and the Mediterranean Sea to the south. Greece has the longest coastline on the
Mediterranean Basin and the 11th longest coastline in the world at 13,676 km (8,498 mi) in length, featuring a vast number of islands, of which 227 are
inhabited. Eighty percent of Greece is mountainous, with Mount Olympus being the highest peak at 2,918 metres (9,573 ft).
</item 3>

<item 4>
Icaria Planum
Icaria Planum is a region on Mars in the Thaumasia quadrangle of Mars that is 566.59 km across and is located at 43.27 S and
</item 4>

<item 5>
Sant Martí d'Empúries
Sant Martí d'Empúries is an entity of the town of L'Escala. It is located next to the ruins of Empúries or Empòrion. Ancient Greeks established the settlement
in the 6th century BC. It was the county seat until 1079 Empúries moved to Castelló d'Empúries place less exposed to attack.
</item 5>

<item 6>
Apulia
It is bordered by the other Italian regions of Molise to the north, Campania to the west, and Basilicata to the southwest. Across the Adriatic and Ionian Seas,
it faces Albania, Bosnia-Herzegovina, Croatia, Greece, and Montenegro. Its capital city is Bari.
</item 6>

<item 7>
Mycenae, New York
Mycenae is a hamlet in the Town of Manlius, within Onondaga County, USA. It lies at the meeting point of New York Route 5 and Route 290. Mycenae is located at
43° 02' 56" North, 75° 55' 50" West. Presumably the hamlet was named after the ancient Greek city of Mycenae.
</item 7>

<item 8>
Sikyona
Sikyona () is a municipality in Corinthia, Greece. The seat of the municipality is in Kiato. Sikyona takes its name from the ancient city Sicyon, which was
located in the same territory.
</item 8>

<item 9>
Greece
Phytogeographically, Greece belongs to the Boreal Kingdom and is shared between the East Mediterranean province of the Mediterranean Region and the Illyrian
province of the Circumboreal Region. According to the World Wide Fund for Nature and the European Environment Agency, the territory of Greece can be subdivided
into six ecoregions: the Illyrian deciduous forests, Pindus Mountains mixed forests, Balkan mixed forests, Rhodope montane mixed forests, Aegean and Western
Turkey sclerophyllous and mixed forests and Crete Mediterranean forests.
</item 9>

<item 10>
Heraklion International Airport
Heraklion International Airport "Nikos Kazantzakis" is the primary airport on the island of Crete, Greece, and the country's second busiest airport after Athens
International Airport. It is located about 5 km east of the main city centre of Heraklion, near the municipality of Nea Alikarnassos. It is a shared
civil/military facility. The airport is named after Heraklion native Nikos Kazantzakis, a Greek writer and philosopher. Nikos Kazantzakis Airport is Crete's
main and busiest airport, serving Heraklion (Ηράκλειο), Aghios Nikolaos (Άγιος Νικόλαος), Malia (Mάλλια), Hersonissos (Χερσόνησος), Stalida (Σταλίδα), Elounda
(Ελούντα) and other resorts.
</item 10>
=== END ITEM id=ef88bd1ad21eb626 ===

=== ITEM id=e4004b77227b6a9a ===
Gold sentences and facts:
Sentence 0: Anhua Gao was born in 1949 in Nanjing, Jiangsu Province, China. Gao's parents were both veteran Communists, and People's Liberation Army (PLA) high officials. Both parents died when Gao was a small child, of a combination of the effects of malnutrition and very poor medical care. After their deaths, they were hailed as revolutionary martyrs by the Maoist government, a title which protected Gao and her siblings from the worst excesses of the Cultural Revolution but did not spare Gao extreme hardship, persecution and even torture.
  Fact 0.0: Anhua Gao was born in 1949.
  Fact 0.1: Anhua Gao was born in Nanjing, Jiangsu Province, China.
  Fact 0.2: Gao's parents were both veteran Communists.
  Fact 0.3: Gao's parents were both People's Liberation Army (PLA) high officials.
  Fact 0.4: Both of Gao's parents died when Gao was a small child.
  Fact 0.5: Gao's parents died of a combination of the effects of malnutrition and very poor medical care.
  Fact 0.6: After Gao's parents' deaths, they were hailed as revolutionary martyrs by the Maoist government.
  Fact 0.7: The title of revolutionary martyr protected Gao and her siblings from the worst excesses of the Cultural Revolution.
  Fact 0.8: The title of revolutionary martyr did not spare Gao extreme hardship.
  Fact 0.9: The title of revolutionary martyr did not spare Gao persecution.
  Fact 0.10: The title of revolutionary martyr did not spare Gao even torture.
Sentence 1: Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China. It is a subsidiary of Jiangsu Yaxing that was founded in 1998. Buses are produced under the "Yaxing", "Yangtse（Yangzlv）", and more recently Asiastar brands.
  Fact 1.0: Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer.
  Fact 1.1: Yaxing Coach is based in Yangzhou, Jiangsu, China.
  Fact 1.2: Yaxing Coach is a subsidiary of Jiangsu Yaxing.
  Fact 1.3: Jiangsu Yaxing was founded in 1998.
  Fact 1.4: Buses are produced under the "Yaxing" brand.
  Fact 1.5: Buses are produced under the "Yangtse（Yangzlv）" brand.
  Fact 1.6: Buses are more recently produced under the Asiastar brand.
Sentence 2: Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to early Tang.
  Fact 2.0: Archaeological discovery shows that "Nanjing Man" lived more than 500 thousand years ago.
  Fact 2.1: Zun, a kind of wine vessel, was found to exist in the Beiyinyangying culture of Nanjing about 5000 years ago.
  Fact 2.2: In the late Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state.
  Fact 2.3: According to some historians, the first stop of Taibo of Zhou in Jiangnan was in the Nanjing area, based on discoveries in Taowu and Hushu culture.
  Fact 2.4: According to legend, Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC.
  Fact 2.5: In 473 BC, the State of Yue conquered Wu.
  Fact 2.6: In 473 BC, the State of Yue constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate.
  Fact 2.7: In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing.
  Fact 2.8: Jinling Yi was renamed Moling (秣陵) during the reign of Qin Shi Huang.
  Fact 2.9: Since then, the city of Nanjing experienced destruction and renewal many times.
  Fact 2.10: The Nanjing area was successively part of Kuaiji, Zhang and Danyang prefectures in the Qin and Han dynasties.
  Fact 2.11: The Nanjing area was part of the Yangzhou region, which was established as one of the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in the Han dynasty (106 BC).
  Fact 2.12: Nanjing was later the capital city of Danyang Prefecture.
  Fact 2.13: Nanjing had been the capital city of Yangzhou for about 400 years, from late Han to early Tang.

Retrieved items:
<item 1>
Nanjing
Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in
Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in
Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to
early Tang.
</item 1>

<item 2>
Nanjing
Nanjing ( listen; Chinese: 南京, "Southern Capital") is the city situated in the heartland of lower Yangtze River region in China, which has long been a major
centre of culture, education, research, politics, economy, transport networks and tourism. It is the capital city of Jiangsu province of People's Republic of
China and the second largest city in East China, with a total population of 8,216,100, and legally the capital of Republic of China which lost the mainland
during the civil war. The city whose name means "Southern Capital" has a prominent place in Chinese history and culture, having served as the capitals of
various Chinese dynasties, kingdoms and republican governments dating from the 3rd century AD to 1949. Prior to the advent of pinyin romanization, Nanjing's
city name was spelled as Nanking or Nankin.
</item 2>

<item 3>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 3>

<item 4>
Anhua Gao
Anhua Gao was born in 1949 in Nanjing, Jiangsu Province, China. Gao's parents were both veteran Communists, and People's Liberation Army (PLA) high officials.
Both parents died when Gao was a small child, of a combination of the effects of malnutrition and very poor medical care. After their deaths, they were hailed
as revolutionary martyrs by the Maoist government, a title which protected Gao and her siblings from the worst excesses of the Cultural Revolution but did not
spare Gao extreme hardship, persecution and even torture.
</item 4>

<item 5>
Yaxing Coach
Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China. It is a subsidiary of Jiangsu Yaxing that was
founded in 1998. Buses are produced under the "Yaxing", "Yangtse（Yangzlv）", and more recently Asiastar brands.
</item 5>

<item 6>
History of Beijing
From 1279 onward, with the exception of two interludes from 1368 to 1420 and 1928 to 1949, Beijing would remain as China's capital, serving as the seat of power
for the Ming dynasty (1421 -- 1644), the Manchu - led Qing dynasty (1644 -- 1912), the early Republic of China (1912 -- 1928) and now the People's Republic of
China (1949 -- present).
</item 6>

<item 7>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 7>

<item 8>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 8>

<item 9>
Nanjing
The Xinhai Revolution led to the founding of the Republic of China in January 1912 with Sun Yat-sen as the first provisional president and Nanking was selected
as its new capital. However, the Qing Empire controlled large regions to the north, so revolutionaries asked Yuan Shikai to replace Sun as president in exchange
for the abdication of Puyi, the Last Emperor. Yuan demanded the capital be Beijing (closer to his power base).
</item 9>

<item 10>
History of Beijing
The city of Beijing has a long and rich history that dates back over 3,000 years. Prior to the unification of China by the First Emperor in 221 BC, Beijing had
been for centuries the capital of the ancient states of Ji and Yan. During the first millennia of imperial rule, Beijing was a provincial city in northern
China. Its stature grew in the 10th to the 13th centuries when the nomadic Khitan and forest - dwelling Jurchen peoples from beyond the Great Wall expanded
southward and made the city a capital of their dynasties, the Liao and Jin. When Kublai Khan made Dadu the capital of the Mongol - led Yuan dynasty (1279 --
1368), all of China was ruled from Beijing for the first time.
</item 10>
=== END ITEM id=e4004b77227b6a9a ===

=== ITEM id=b19ff8c3599306fa ===
Gold sentences and facts:
Sentence 0: USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
  Fact 0.0: USS 'Mahan' (DLG-11/DDG-42) was a guided missile destroyer in the United States Navy.
  Fact 0.1: USS 'Mahan' was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914).
  Fact 0.2: USS 'Mahan' was laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957.
  Fact 0.3: USS 'Mahan' was launched on 7 October 1959.
  Fact 0.4: USS 'Mahan' was sponsored by Mrs. H. P. Smith, wife of Vice Adm. Harold Page Smith.
  Fact 0.5: USS 'Mahan' was commissioned on 25 December 1960.
  Fact 0.6: USS 'Mahan' was reclassified as a guided missile destroyer on 30 June 1975.
  Fact 0.7: USS 'Mahan' was designated DDG-42 when reclassified.
  Fact 0.8: USS 'Mahan' was decommissioned on 15 June 1993.
  Fact 0.9: USS 'Mahan' was stricken from the Naval Vessel Register on 15 June 1993.
Sentence 1: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the 1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
  Fact 1.0: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) was the 'frigate'.
  Fact 1.1: The first major post-war U.S. Navy warships were originally designated destroyer leaders.
  Fact 1.2: The first major post-war U.S. Navy warships were reclassified in 1975 as guided missile cruisers, except those that became guided missile destroyers.
  Fact 1.3: The first major post-war U.S. Navy warships grew out of the last all-gun destroyers of the 1950s.
  Fact 1.4: In the middle 1970s, a class of ships entered service, optimized for anti-submarine warfare.
  Fact 1.5: A special class of guided missile destroyers was produced for the Shah of Iran.
  Fact 1.6: Due to the Iranian Revolution, these ships could not be delivered to Iran.
  Fact 1.7: These ships were added to the U.S. Navy.
Sentence 2: The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from, and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
  Fact 2.0: The United States Navy's 'Sea, Air, and Land' Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force.
  Fact 2.1: The Navy SEALs are a component of the Naval Special Warfare Command.
  Fact 2.2: Among the Navy SEALs' main functions is conducting small-unit maritime military operations.
  Fact 2.3: The small-unit maritime operations originate from, and return to, a river, ocean, swamp, delta, or coastline.
  Fact 2.4: The Navy SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.

Retrieved items:
<item 1>
USS MacLeish (DD-220)
USS "MacLeish" (DD-220/AG-87) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Lieutenant Kenneth MacLeish.
</item 1>

<item 2>
USS Sanderling (AM-37)
USS "Sanderling" (AM-37) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 2>

<item 3>
United States Navy SEALs
The Navy needed to determine its role within the special operations arena. In March 1961, Admiral Arleigh Burke, the Chief of Naval Operations, recommended the
establishment of guerrilla and counter-guerrilla units. These units would be able to operate from sea, air or land. This was the beginning of the Navy SEALs.
All SEALs came from the Navy's Underwater Demolition Teams, who had already gained extensive experience in commando warfare in Korea; however, the Underwater
Demolition Teams were still necessary to the Navy's amphibious force.
</item 3>

<item 4>
USS Balch (DD-363)
USS "Balch" (DD-363) was a "Porter"-class destroyer in the United States Navy. She is named for Admiral George Beall Balch.
</item 4>

<item 5>
USS Daly (DD-519)
USS "Daly" (DD-519), a "Fletcher"-class destroyer, was a ship of the United States Navy named for Marine Sergeant Major Daniel Daly, (1873–1937), one of the
very few people to be twice awarded the Medal of Honor.
</item 5>

<item 6>
USS Mahan (DDG-42)
USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The
ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife
of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated
DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
</item 6>

<item 7>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 7>

<item 8>
HMS Seal (1897)
HMS "Seal" was a B-class torpedo boat destroyer of the British Royal Navy. She was completed by Laird, Son & Company, Birkenhead, in 1897.
</item 8>

<item 9>
United States Navy SEALs
The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a
component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from,
and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
</item 9>

<item 10>
USS Dour (AM-223)
USS "Dour" (AM-223) was an built for the United States Navy during World War II. She was awarded three battle stars for service in the Pacific during World War
II. She was decommissioned in March 1947 and placed in reserve. While she remained in reserve, "Dour" was reclassified as MSF-223 in February 1955 but never
reactivated. In October 1962, she was sold to the Mexican Navy and renamed ARM "DM-16". She was stricken from Mexican Navy service in 1986, but her ultimate
fate is not reported in secondary sources.
</item 10>
=== END ITEM id=b19ff8c3599306fa ===

=== ITEM id=a42e559f417e984a ===
Gold sentences and facts:
Sentence 0: Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m. Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
  Fact 0.0: Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt.
  Fact 0.1: Permission to Fly was released on July 22, 2008 to all Limited Too stores only.
  Fact 0.2: Permission to Fly was released on iTunes in September 2008.
  Fact 0.3: Permission to Fly was given a physical release on August 26, 2008.
  Fact 0.4: The worldwide premiere of Permission to Fly was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time.
  Fact 0.5: The encore of Permission to Fly aired on July 21, 2008 at 10:00 a.m. Pacific Time and 1:00 p.m. Eastern Time.
  Fact 0.6: For unknown reasons, Permission to Fly was removed from the iTunes Store on September 19, 2008.
Sentence 1: No Ordinary Girl is the debut album by Jordan Pruitt, released in the United States on February 6, 2007 by Hollywood Records. The album debuted and peaked at number sixty-four on the "Billboard" 200 with 14,000 copies sold in its first week and to date has sold 187,887 in the United States. This album had moderate success because of the songs included in the Disney Channel movies "Read It and Weep" and "Jump In". Pruitt supported the album with "The Cheetah Girls The Party's Just Begun Tour" and "".
  Fact 1.0: No Ordinary Girl is the debut album by Jordan Pruitt.
  Fact 1.1: No Ordinary Girl was released in the United States on February 6, 2007 by Hollywood Records.
  Fact 1.2: No Ordinary Girl debuted and peaked at number sixty-four on the Billboard 200.
  Fact 1.3: No Ordinary Girl sold 14,000 copies in its first week.
  Fact 1.4: No Ordinary Girl has sold 187,887 copies in the United States to date.
  Fact 1.5: No Ordinary Girl had moderate success because of songs included in the Disney Channel movies 'Read It and Weep' and 'Jump In'.
  Fact 1.6: Jordan Pruitt supported No Ordinary Girl with 'The Cheetah Girls The Party's Just Begun Tour'.

Retrieved items:
<item 1>
Airplay (band)
Airplay was a short-lived American band, formed by David Foster and Jay Graydon. The band released a self-titled album in 1980, containing "Nothin' You Can Do
About It" (originally recorded by The Manhattan Transfer) and a cover of the Earth, Wind & Fire hit "After the Love Has Gone", written by Foster and Graydon
with Bill Champlin.
</item 1>

<item 2>
No Ordinary Girl
No Ordinary Girl is the debut album by Jordan Pruitt, released in the United States on February 6, 2007 by Hollywood Records. The album debuted and peaked at
number sixty-four on the "Billboard" 200 with 14,000 copies sold in its first week and to date has sold 187,887 in the United States. This album had moderate
success because of the songs included in the Disney Channel movies "Read It and Weep" and "Jump In". Pruitt supported the album with "The Cheetah Girls The
Party's Just Begun Tour" and "".
</item 2>

<item 3>
Flyin' the Koop
Flyin' the Koop is the second solo album by New Orleans drummer Stanton Moore. The album includes funk, rock and jazz. Moore's line-up for "Flyin' the Koop" is
in part a combination of musicians with whom he played at a "SuperJam" at Tipitina's during Jazz Fest 2000.
</item 3>

<item 4>
Let Your Spirit Fly
"Let Your Spirit Fly" is a song performed by Jan Johansen and Pernilla Wahlgren in Sweden's preselection for the Eurovision Song Contest, Melodifestivalen 2003.
The song finished in second place.
</item 4>

<item 5>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 5>

<item 6>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 6>

<item 7>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 7>

<item 8>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 8>

<item 9>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 9>

<item 10>
Mickey Mouse Disco
Mickey Mouse Disco is an album released by Disneyland Records in 1979. A late entry in the genre of disco, "Mickey Mouse Disco" included disco versions of
Disney songs and Disney-fied versions of disco hits. The album was re-released on CD in 1995, and is currently available for download from iTunes. On April 13,
2019, the original LP was reissued for the annual Record Store Day.
</item 10>
=== END ITEM id=a42e559f417e984a ===

=== ITEM id=fd2f8fab513f6838 ===
Gold sentences and facts:
Sentence 0: USB was designed to standardize the connection of computer peripherals (including keyboards, pointing devices, digital cameras, printers, portable media players, disk drives and network adapters) to personal computers, both to communicate and to supply electric power. It has become commonplace on other devices, such as smartphones, PDAs and video game consoles. USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports, as well as separate power chargers for portable devices.
  Fact 0.0: USB was designed to standardize the connection of computer peripherals to personal computers.
  Fact 0.1: USB was designed to standardize the connection of computer peripherals, including keyboards, pointing devices, digital cameras, printers, portable media players, disk drives and network adapters, to personal computers.
  Fact 0.2: USB was designed to both communicate with and supply electric power to computer peripherals.
  Fact 0.3: USB has become commonplace on other devices, such as smartphones, PDAs and video game consoles.
  Fact 0.4: USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports.
  Fact 0.5: USB has effectively replaced separate power chargers for portable devices.
Sentence 1: A unit load is defined as 100 mA in USB 1.x and 2.0, and 150 mA in USB 3.0. A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500 mA), or six unit loads in USB 3.0 (900 mA). There are two types of devices: low-power and high-power. A low-power device (such as a USB HID) draws at most one-unit load, with minimum operating voltage of 4.4 V in USB 2.0, and 4 V in USB 3.0. A high-power device draws, at most, the maximum number of unit loads the standard permits. Every device functions initially as low-power (including high-power functions during their low-power enumeration phases), but may request high-power, and get it if available on the providing bus.
  Fact 1.0: A unit load is defined as 100 mA in USB 1.x and 2.0.
  Fact 1.1: A unit load is defined as 150 mA in USB 3.0.
  Fact 1.2: A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500 mA).
  Fact 1.3: A device may draw a maximum of six unit loads from a port in USB 3.0 (900 mA).
  Fact 1.4: There are two types of devices: low-power and high-power.
  Fact 1.5: A low-power device (such as a USB HID) draws at most one unit load.
  Fact 1.6: A low-power device has a minimum operating voltage of 4.4 V in USB 2.0.
  Fact 1.7: A low-power device has a minimum operating voltage of 4 V in USB 3.0.
  Fact 1.8: A high-power device draws at most the maximum number of unit loads the standard permits.
  Fact 1.9: Every device functions initially as low-power, including high-power functions during their low-power enumeration phases.
  Fact 1.10: A device may request high-power and get it if available on the providing bus.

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
USB
Firstly conceived and still used today for optical storage devices (CD-RW drives, DVD drives, etc.), several manufacturers offer external portable USB hard disk
drives, or empty enclosures for disk drives. These offer performance comparable to internal drives, limited by the current number and types of attached USB
devices, and by the upper limit of the USB interface (in practice about 30 MB/s for USB 2.0 and potentially 400 MB/s or more for USB 3.0). These external drives
typically include a "translating device" that bridges between a drive's interface to a USB interface port. Functionally, the drive appears to the user much like
an internal drive. Other competing standards for external drive connectivity include eSATA, ExpressCard, FireWire (IEEE 1394), and most recently Thunderbolt.
</item 2>

<item 3>
USB
A unit load is defined as 100 mA in USB 1.x and 2.0, and 150 mA in USB 3.0. A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500
mA), or six unit loads in USB 3.0 (900 mA). There are two types of devices: low-power and high-power. A low-power device (such as a USB HID) draws at most
one-unit load, with minimum operating voltage of 4.4 V in USB 2.0, and 4 V in USB 3.0. A high-power device draws, at most, the maximum number of unit loads the
standard permits. Every device functions initially as low-power (including high-power functions during their low-power enumeration phases), but may request
high-power, and get it if available on the providing bus.
</item 3>

<item 4>
USB
USB 2.0 provides for a maximum cable length of 5 meters for devices running at Hi Speed (480 Mbit/s). The primary reason for this limit is the maximum allowed
round-trip delay of about 1.5 μs. If USB host commands are unanswered by the USB device within the allowed time, the host considers the command lost. When
adding USB device response time, delays from the maximum number of hubs added to the delays from connecting cables, the maximum acceptable delay per cable
amounts to 26 ns. The USB 2.0 specification requires that cable delay be less than 5.2 ns per meter (192 000 km/s, which is close to the maximum achievable
transmission speed for standard copper wire).
</item 4>

<item 5>
USB
USB was designed to standardize the connection of computer peripherals (including keyboards, pointing devices, digital cameras, printers, portable media
players, disk drives and network adapters) to personal computers, both to communicate and to supply electric power. It has become commonplace on other devices,
such as smartphones, PDAs and video game consoles. USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports, as well as
separate power chargers for portable devices.
</item 5>

<item 6>
USB
Some non-standard USB devices use the 5 V power supply without participating in a proper USB network, which negotiates power draw with the host interface. These
are usually called USB decorations.[citation needed] Examples include USB-powered keyboard lights, fans, mug coolers and heaters, battery chargers, miniature
vacuum cleaners, and even miniature lava lamps. In most cases, these items contain no digital circuitry, and thus are not standard compliant USB devices. This
may cause problems with some computers, such as drawing too much current and damaging circuitry. Prior to the Battery Charging Specification, the USB
specification required that devices connect in a low-power mode (100 mA maximum) and communicate their current requirements to the host, which then permits the
device to switch into high-power mode.
</item 6>

<item 7>
USB
A group of seven companies began the development of USB in 1994: Compaq, DEC, IBM, Intel, Microsoft, NEC, and Nortel. The goal was to make it fundamentally
easier to connect external devices to PCs by replacing the multitude of connectors at the back of PCs, addressing the usability issues of existing interfaces,
and simplifying software configuration of all devices connected to USB, as well as permitting greater data rates for external devices. A team including Ajay
Bhatt worked on the standard at Intel; the first integrated circuits supporting USB were produced by Intel in 1995.
</item 7>

<item 8>
USB
The micro plug design is rated for at least 10,000 connect-disconnect cycles, which is more than the mini plug design. The micro connector is also designed to
reduce the mechanical wear on the device; instead the easier-to-replace cable is designed to bear the mechanical wear of connection and disconnection. The
Universal Serial Bus Micro-USB Cables and Connectors Specification details the mechanical characteristics of micro-A plugs, micro-AB receptacles (which accept
both micro-A and micro-B plugs), and micro-B plugs and receptacles, along with a standard-A receptacle to micro-A plug adapter.
</item 8>

<item 9>
USB
In general, USB cables have only plugs on their ends, while hosts and devices have only receptacles. Hosts almost universally have Type-A receptacles, while
devices have one or another Type-B variety. Type-A plugs mate only with Type-A receptacles, and the same applies to their Type-B counterparts; they are
deliberately physically incompatible. However, an extension to the USB standard specification called USB On-The-Go (OTG) allows a single port to act as either a
host or a device, which is selectable by the end of the cable that plugs into the receptacle on the OTG-enabled unit. Even after the cable is hooked up and the
units are communicating, the two units may "swap" ends under program control. This capability is meant for units such as PDAs in which the USB link might
connect to a PC's host port as a device in one instance, yet connect as a host itself to a keyboard and mouse device in another instance.
</item 9>

<item 10>
USB
The design architecture of USB is asymmetrical in its topology, consisting of a host, a multitude of downstream USB ports, and multiple peripheral devices
connected in a tiered-star topology. Additional USB hubs may be included in the tiers, allowing branching into a tree structure with up to five tier levels. A
USB host may implement multiple host controllers and each host controller may provide one or more USB ports. Up to 127 devices, including hub devices if
present, may be connected to a single host controller. USB devices are linked in series through hubs. One hub—built into the host controller—is the root hub.
</item 10>
=== END ITEM id=fd2f8fab513f6838 ===
