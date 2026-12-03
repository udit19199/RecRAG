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

=== ITEM id=303c4a25873e0dbe ===
Gold sentences and facts:
Sentence 0: The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
  Fact 0.0: The Warsaw Treaty's organization was two-fold.
  Fact 0.1: The Political Consultative Committee of the Warsaw Treaty handled political matters.
  Fact 0.2: The Combined Command of Pact Armed Forces of the Warsaw Treaty controlled the assigned multi-national forces.
  Fact 0.3: The Warsaw Treaty organization had headquarters in Warsaw, Poland.
  Fact 0.4: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization commands and controls all the military forces of the member countries.
  Fact 0.5: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Minister of Defense of the USSR.
  Fact 0.6: The Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR.
  Fact 0.7: Although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
Sentence 1: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries and, typically, each new monarch conceded them further privileges. Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth. Despite having a king, Poland was called the nobility's Commonwealth because the king was elected by all interested members of hereditary nobility and Poland was considered to be the property of this class, not of the king or the ruling dynasty. This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty (first the Piasts, then the Jagiellons), and the selection by the nobility of the Polish king from among the dynasty's female-line descendants.
  Fact 1.0: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries.
  Fact 1.1: Each new monarch typically conceded the Polish nobility further privileges.
  Fact 1.2: These privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth.
  Fact 1.3: Poland was called the nobility's Commonwealth despite having a king.
  Fact 1.4: The king of Poland was elected by all interested members of hereditary nobility.
  Fact 1.5: Poland was considered to be the property of the hereditary nobility, not of the king or the ruling dynasty.
  Fact 1.6: This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty.
  Fact 1.7: The old royal dynasty was first the Piasts, then the Jagiellons.
  Fact 1.8: The nobility selected the Polish king from among the dynasty's female-line descendants.
Sentence 2: At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941 after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
  Fact 2.0: At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states such as British India.
  Fact 2.1: Within days of the start of the war, the independent Dominions of the British Commonwealth joined the Allies: Australia, Canada, New Zealand and South Africa.
  Fact 2.2: After the start of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies.
  Fact 2.3: The Soviet Union first cooperated with Germany in invading Poland while remaining neutral in the Allied-Axis conflict.
  Fact 2.4: The Soviet Union joined the Allies in June 1941 after being invaded by Germany.
  Fact 2.5: The United States provided war materiel and money to the Allies all along.
  Fact 2.6: The United States officially joined the Allies in December 1941 after the Japanese attack on Pearl Harbor.
  Fact 2.7: China had been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937.
  Fact 2.8: China officially joined the Allies in 1941.

Retrieved items:
<item 1>
Allies of World War II
The Allies of World War II, called the United Nations from the 1 January 1942 declaration, were the countries that together opposed the Axis powers during the
Second World War (1939 -- 1945). The Allies promoted the alliance as seeking to stop German, Japanese and Italian aggression.
</item 1>

<item 2>
Southern Europe
The Nazi regime under Adolf Hitler came to power in 1933, and along with Mussolini's Italy sought to gain control of the continent by the Second World War.
Following the Allied victory in the Second World War, Europe was divided by the Iron Curtain. The countries in Southeastern Europe were dominated by the Soviet
Union and became communist states. The major non-communist Southern European countries joined a US-led military alliance (NATO) and formed the European Economic
Community amongst themselves. The countries in the Soviet sphere of influence joined the military alliance known as the Warsaw Pact and the economic bloc called
Comecon. Yugoslavia was neutal.
</item 2>

<item 3>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 3>

<item 4>
Declaration of war by the United States
The last time the United States declared war on any nation was in 1942, when war was declared against Axis - allied Hungary, Bulgaria, and Romania, because
President Franklin Roosevelt thought it was improper to engage in hostilities against a country without a declaration of war. Since then, every American
president has used military force without a declaration of war.
</item 4>

<item 5>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
</item 5>

<item 6>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 6>

<item 7>
Warsaw Pact
For 36 years, NATO and the Warsaw Pact never directly waged war against each other in Europe; the United States and the Soviet Union and their respective allies
implemented strategic policies aimed at the containment of each other in Europe, while working and fighting for influence within the wider Cold War on the
international stage.
</item 7>

<item 8>
NATO
The North Atlantic Treaty Organization (NATO / ˈneɪtoʊ /; French: Organisation du Traité de l'Atlantique Nord; OTAN), also called the North Atlantic Alliance,
is an intergovernmental military alliance between 29 North American and European countries. The organization implements the North Atlantic Treaty that was
signed on 4 April 1949. NATO constitutes a system of collective defence whereby its independent member states agree to mutual defence in response to an attack
by any external party. NATO's Headquarters are located in Haren, Brussels, Belgium, while the headquarters of Allied Command Operations is near Mons, Belgium.
</item 8>

<item 9>
Warsaw Pact
In 1956, following the declaration of the Imre Nagy government of withdrawal of Hungary from the Warsaw Pact, Soviet troops entered the country and removed the
government. Soviet forces crushed the nationwide revolt, leading to the death of an estimated 2,500 Hungarian citizens.
</item 9>

<item 10>
Central Intelligence Agency
On 18 June 1948, the National Security Council issued Directive 10/2 calling for covert action against the USSR, and granting the authority to carry out covert
operations against "hostile foreign states or groups" that could, if needed, be denied by the U.S. government. To this end, the Office of Policy Coordination
was created inside the new CIA. The OPC was quite unique; Frank Wisner, the head of the OPC, answered not to the CIA Director, but to the secretaries of
defense, state, and the NSC, and the OPC's actions were a secret even from the head of the CIA. Most CIA stations had two station chiefs, one working for the
OSO, and one working for the OPC.
</item 10>

<item 11>
Molotov–Ribbentrop Pact
Soviet propaganda and representatives went to great lengths to minimize the importance of the fact that they had opposed and fought against the Nazis in various
ways for a decade prior to signing the Pact. Upon signing the pact, Molotov tried to reassure the Germans of his good intentions by commenting to journalists
that "fascism is a matter of taste". For its part, Nazi Germany also did a public volte-face regarding its virulent opposition to the Soviet Union, though
Hitler still viewed an attack on the Soviet Union as "inevitable".[citation needed]
</item 11>

<item 12>
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 12>

<item 13>
Molotov–Ribbentrop Pact
On 22 August, one day after the talks broke down with France and Britain, Moscow revealed that Ribbentrop would visit Stalin the next day. This happened while
the Soviets were still negotiating with the British and French missions in Moscow. With the Western nations unwilling to accede to Soviet demands, Stalin
instead entered a secret Nazi–Soviet pact. On 24 August a 10-year non-aggression pact was signed with provisions that included: consultation, arbitration if
either party disagreed, neutrality if either went to war against a third power, no membership of a group "which is directly or indirectly aimed at the other".
</item 13>

<item 14>
Molotov–Ribbentrop Pact
The stated clauses of the Nazi-Soviet non-aggression pact were a guarantee of non-belligerence by each party towards the other, and a written commitment that
neither party would ally itself to, or aid, an enemy of the other party. In addition to stipulations of non-aggression, the treaty included a secret protocol
that divided territories of Romania, Poland, Lithuania, Latvia, Estonia, and Finland into German and Soviet "spheres of influence", anticipating potential
"territorial and political rearrangements" of these countries. Thereafter, Germany invaded Poland on 1 September 1939. After the Soviet–Japanese ceasefire
agreement took effect on 16 September, Stalin ordered his own invasion of Poland on 17 September. Part of southeastern (Karelia) and Salla region in Finland
were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania, and parts of Romania (Bessarabia,
Northern Bukovina, and the Hertza region). Concern about ethnic Ukrainians and Belarusians had been proffered as justification for the Soviet invasion of
Poland.
</item 14>

<item 15>
Molotov–Ribbentrop Pact
In August 1940, the Soviet Union briefly suspended its deliveries under their commercial agreement after their relations were strained following disagreement
over policy in Romania, the Soviet war with Finland, Germany falling behind in its deliveries of goods under the pact and with Stalin worried that Hitler's war
with the West might end quickly after France signed an armistice. The suspension created significant resource problems for Germany. By the end of August,
relations improved again as the countries had redrawn the Hungarian and Romanian borders, settled some Bulgarian claims and Stalin was again convinced that
Germany would face a long war in the west with Britain's improvement in its air battle with Germany and the execution of an agreement between the United States
and Britain regarding destroyers and bases. However, in late August, Germany arranged its own occupation of Romania, targeting oil fields. The move raised
tensions with the Soviets, who responded that Germany was supposed to have consulted with the Soviet Union under Article III of the Molotov–Ribbentrop Pact.
</item 15>

<item 16>
Warsaw
After World War II, under a Communist regime set up by the conquering Soviets, the "Bricks for Warsaw" campaign was initiated, and large prefabricated housing
projects were erected in Warsaw to address the housing shortage, along with other typical buildings of an Eastern Bloc city, such as the Palace of Culture and
Science, a gift from the Soviet Union. The city resumed its role as the capital of Poland and the country's centre of political and economic life. Many of the
historic streets, buildings, and churches were restored to their original form. In 1980, Warsaw's historic Old Town was inscribed onto UNESCO's World Heritage
list.
</item 16>

<item 17>
Military history of the United States
World War II holds a special place in the American psyche as the country's greatest triumph, and the U.S. military personnel of World War II are frequently
referred to as "the Greatest Generation." Over 16 million served (about 11% of the population), and over 400,000 died during the war. The U.S. emerged as one of
the two undisputed superpowers along with the Soviet Union, and unlike the Soviet Union, the U.S. homeland was virtually untouched by the ravages of war. During
and following World War II, the United States and Britain developed an increasingly strong defense and intelligence relationship. Manifestations of this include
extensive basing of U.S. forces in the UK, shared intelligence, shared military technology (e.g. nuclear technology), and shared procurement.
</item 17>

<item 18>
Member states of NATO
Of the 29 member countries, two are located in North America (Canada and the United States) and 27 are European countries while Turkey is in Eurasia. All
members have militaries, except for Iceland which does not have a typical army (but does, however, have a coast guard and a small unit of civilian specialists
for NATO operations). Three of NATO's members are nuclear weapons states: France, the United Kingdom, and the United States. NATO has 12 original founding
member nation states, and from 18 February 1952 to 6 May 1955, it added three more member nations, and a fourth on 30 May 1982. After the end of the Cold War,
NATO added 13 more member nations (10 former Warsaw Pact members and three former Yugoslav republics) from 12 March 1999 to 5 June 2017.
</item 18>

<item 19>
Warsaw Pact
While the Warsaw Pact was established as a balance of power or counterweight to NATO, there was no direct confrontation between them. Instead, the conflict was
fought on an ideological basis. Both NATO and the Warsaw Pact led to the expansion of military forces and their integration into the respective blocs. The
Warsaw Pact's largest military engagement was Warsaw Pact invasion of Czechoslovakia (with the participation of all Pact nations except Romania and Albania).
The Pact failed to function when the Revolutions of 1989 spread through Eastern Europe, beginning with the Solidarity movement in Poland and its success in June
1989.
</item 19>

<item 20>
Warsaw Pact
On 25 February 1991, the Pact was declared at an end at a meeting of defense and foreign ministers from the remaining member states meeting in Hungary. On 1
July 1991, the Czechoslovak President Václav Havel formally declared an end to the Warsaw Treaty Organization of Friendship, Co-operation, and Mutual Assistance
which had been established in 1955. The USSR itself was dissolved in December 1991.
</item 20>

<item 21>
Warsaw Pact
The strategy behind the formation of the Warsaw Pact was driven by the desire of the Soviet Union to dominate Central and Eastern Europe. This policy was driven
by ideological and geostrategic reasons. Ideologically, the Soviet Union arrogated the right to define socialism and communism and act as the leader of the
global socialist movement. A corollary to this idea was the necessity of intervention if a country appeared to be violating core socialist ideas and Communist
Party functions, which was explicitly stated in the Brezhnev Doctrine. Geostrategic principles also drove the Soviet Union to prevent invasion of its territory
by Western European powers.
</item 21>

<item 22>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 22>

<item 23>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 23>

<item 24>
Warsaw
Warsaw remained the capital of the Polish–Lithuanian Commonwealth until 1796, when it was annexed by the Kingdom of Prussia to become the capital of the
province of South Prussia. Liberated by Napoleon's army in 1806, Warsaw was made the capital of the newly created Duchy of Warsaw. Following the Congress of
Vienna of 1815, Warsaw became the centre of the Congress Poland, a constitutional monarchy under a personal union with Imperial Russia. The Royal University of
Warsaw was established in 1816.
</item 24>

<item 25>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 25>

<item 26>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 26>

<item 27>
Member states of NATO
NATO has added new members seven times since its founding in 1949, and since 2017 NATO has had 29 members. Twelve countries were part of the founding of NATO:
Belgium, Canada, Denmark, France, Iceland, Italy, Luxembourg, the Netherlands, Norway, Portugal, the United Kingdom, and the United States. In 1952, Greece and
Turkey became members of the Alliance, joined later by West Germany (in 1955) and Spain (in 1982). In 1990, with the reunification of Germany, NATO grew to
include the former country of East Germany. Between 1994 and 1997, wider forums for regional cooperation between NATO and its neighbors were set up, including
the Partnership for Peace, the Mediterranean Dialogue initiative and the Euro - Atlantic Partnership Council. In 1997, three former Warsaw Pact countries,
Hungary, the Czech Republic, and Poland, were invited to join NATO. After this fourth enlargement in 1999, the Vilnius group of The Baltics and seven East
European countries formed in May 2000 to cooperate and lobby for further NATO membership.
</item 27>

<item 28>
Szlachta
The Polish nobility enjoyed many rights that were not available to the noble classes of other countries and, typically, each new monarch conceded them further
privileges. Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth. Despite having a king, Poland was called the
nobility's Commonwealth because the king was elected by all interested members of hereditary nobility and Poland was considered to be the property of this
class, not of the king or the ruling dynasty. This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal
dynasty (first the Piasts, then the Jagiellons), and the selection by the nobility of the Polish king from among the dynasty's female-line descendants.
</item 28>

<item 29>
Portugal
This in turn led to the establishment of the right-wing dictatorship of the Estado Novo under António de Oliveira Salazar in 1933. Portugal was one of only five
European countries to remain neutral in World War II. From the 1940s to the 1960s, Portugal was a founding member of NATO, OECD and the European Free Trade
Association (EFTA). Gradually, new economic development projects and relocation of mainland Portuguese citizens into the overseas provinces in Africa were
initiated, with Angola and Mozambique, as the largest and richest overseas territories, being the main targets of those initiatives. These actions were used to
affirm Portugal's status as a transcontinental nation and not as a colonial empire.
</item 29>

<item 30>
Gamal Abdel Nasser
Simultaneous with Israel's February raid, the Baghdad Pact was formed between some regional allies of the UK. Nasser considered the Baghdad Pact a threat to his
efforts to eliminate British military influence in the Middle East, and a mechanism to undermine the Arab League and "perpetuate [Arab] subservience to Zionism
and [Western] imperialism". Nasser felt that if he was to maintain Egypt's regional leadership position he needed to acquire modern weaponry to arm his
military. When it became apparent to him that Western countries would not supply Egypt under acceptable financial and military terms, Nasser turned to the
Eastern Bloc and concluded a US$320,000,000 armaments agreement with Czechoslovakia on 27 September. Through the Czechoslovakian arms deal, the balance of power
between Egypt and Israel was more or less equalized and Nasser's role as the Arab leader defying the West was enhanced.
</item 30>

<item 31>
2005 NATO Headquarters summit
The 2005 NATO Headquarters summit was a NATO summit held in the NATO Headquarters, Brussels, Belgium on February 22, 2005. During this summit, NATO leaders
reaffirmed their support for building stability in the Balkans, Afghanistan and Iraq, and commit to strengthening the partnership between NATO and the European
Union.
</item 31>

<item 32>
Molotov–Ribbentrop Pact
In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had
little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany.
Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler
had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the
east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
</item 32>

<item 33>
Allies of World War II
At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British
India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start
of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having
cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941
after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on
Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
</item 33>

<item 34>
United States Army
The United States joined World War II in December 1941 after the Japanese attack on Pearl Harbor. On the European front, U.S. Army troops formed a significant
portion of the forces that captured North Africa and Sicily, and later fought in Italy. On D-Day, June 6, 1944, and in the subsequent liberation of Europe and
defeat of Nazi Germany, millions of U.S. Army troops played a central role. In the Pacific War, U.S. Army soldiers participated alongside the United States
Marine Corps in capturing the Pacific Islands from Japanese control. Following the Axis surrenders in May (Germany) and August (Japan) of 1945, army troops were
deployed to Japan and Germany to occupy the two defeated nations. Two years after World War II, the Army Air Forces separated from the army to become the United
States Air Force in September 1947 after decades of attempting to separate. Also, in 1948, the army was desegregated by order of President Harry S. Truman.
</item 34>

<item 35>
Molotov–Ribbentrop Pact
In response to the publication of the secret protocols and other secret German–Soviet relations documents in the State Department edition Nazi–Soviet Relations
(1948), Stalin published Falsifiers of History, which included the claim that, during the Pact's operation, Stalin rejected Hitler's claim to share in a
division of the world, without mentioning the Soviet offer to join the Axis. That version persisted, without exception, in historical studies, official
accounts, memoirs and textbooks published in the Soviet Union until the Soviet Union's dissolution.
</item 35>

<item 36>
Molotov–Ribbentrop Pact
At the beginning of the 1930s, the Nazi Party's rise to power increased tensions between Germany and the Soviet Union along with other countries with ethnic
Slavs, who were considered "Untermenschen" (inferior) according to Nazi racial ideology. Moreover, the anti-Semitic Nazis associated ethnic Jews with both
communism and financial capitalism, both of which they opposed. Consequently, Nazi theory held that Slavs in the Soviet Union were being ruled by "Jewish
Bolshevik" masters. In 1934, Hitler himself had spoken of an inescapable battle against both Pan-Slavism and Neo-Slavism, the victory in which would lead to
"permanent mastery of the world", though he stated that they would "walk part of the road with the Russians, if that will help us." The resulting manifestation
of German anti-Bolshevism and an increase in Soviet foreign debts caused German–Soviet trade to dramatically decline.
</item 36>

<item 37>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 37>

<item 38>
Slavs
Because of the vastness and diversity of the territory occupied by Slavic people, there were several centers of Slavic consolidation. In the 19th century,
Pan-Slavism developed as a movement among intellectuals, scholars, and poets, but it rarely influenced practical politics and did not find support in some
nations that had Slavic origins. Pan-Slavism became compromised when the Russian Empire started to use it as an ideology justifying its territorial conquests in
Central Europe as well as subjugation of other ethnic groups of Slavic origins such as Poles and Ukrainians, and the ideology became associated with Russian
imperialism. The common Slavic experience of communism combined with the repeated usage of the ideology by Soviet propaganda after World War II within the
Eastern bloc (Warsaw Pact) was a forced high-level political and economic hegemony of the USSR dominated by Russians. A notable political union of the 20th
century that covered most South Slavs was Yugoslavia, but it ultimately broke apart in the 1990s along with the Soviet Union.
</item 38>

<item 39>
Kellogg–Briand Pact
The Kellogg–Briand Pact (or Pact of Paris, officially General Treaty for Renunciation of War as an Instrument of National Policy) is a 1928 international
agreement in which signatory states promised not to use war to resolve "disputes or conflicts of whatever nature or of whatever origin they may be, which may
arise among them". Parties failing to abide by this promise "should be denied of the benefits furnished by [the] treaty". It was signed by Germany, France, and
the United States on 27 August 1928, and by most other states soon after. Sponsored by France and the U.S., the Pact renounced the use of war and calls for the
peaceful settlement of disputes. Similar provisions were incorporated into the Charter of the United Nations and other treaties and it became a stepping-stone
to a more activist American policy. It is named after its authors, United States Secretary of State Frank B. Kellogg and French foreign minister Aristide
Briand. The pact was concluded outside the League of Nations and remains in effect.
</item 39>

<item 40>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 40>

<item 41>
Great power
Over time, the relative power of these five nations fluctuated, which by the dawn of the 20th century had served to create an entirely different balance of
power. Some, such as the United Kingdom and Prussia (as the founder of the newly formed German state), experienced continued economic growth and political
power. Others, such as Russia and Austria-Hungary, stagnated. At the same time, other states were emerging and expanding in power, largely through the process
of industrialization. These countries seeking to attain great power status were: Italy after the Risorgimento, Japan after the Meiji Restoration, and the United
States after its civil war. By the dawn of the 20th century, the balance of world power had changed substantially since the Congress of Vienna. The Eight-Nation
Alliance was a belligerent alliance of eight nations against the Boxer Rebellion in China. It formed in 1900 and consisted of the five Congress powers plus
Italy, Japan, and the United States, representing the great powers at the beginning of 20th century.
</item 41>

<item 42>
Germany
The German government sees development policy as a joint responsibility of the international community. It was the world's third biggest aid donor in 2009 after
the United States and France.In 1999, Chancellor Gerhard Schröder's government defined a new basis for German foreign policy by taking part in the NATO
decisions surrounding the Kosovo War and by sending German troops into combat for the first time since 1945. The governments of Germany and the United States
are close political allies. Cultural ties and economic interests have crafted a bond between the two countries resulting in Atlanticism.
</item 42>

<item 43>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 43>

<item 44>
War on Terror
Support for the U.S. cooled when America made clear its determination to invade Iraq in late 2002. Even so, many of the "coalition of the willing" countries
that unconditionally supported the U.S.-led military action have sent troops to Afghanistan, particular neighboring Pakistan, which has disowned its earlier
support for the Taliban and contributed tens of thousands of soldiers to the conflict. Pakistan was also engaged in the War in North-West Pakistan (Waziristan
War). Supported by U.S. intelligence, Pakistan was attempting to remove the Taliban insurgency and al-Qaeda element from the northern tribal areas.
</item 44>

<item 45>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 45>

<item 46>
Warsaw Pact
In July 1963 the Mongolian People's Republic asked to join the Warsaw Pact under Article 9 of the treaty. For this purpose a special protocol should have been
taken since the text of the treaty applied only to Europe. Due to the emerging Sino-Soviet split, Mongolia remained on observer status. Soviet stationing troops
were agreed to stay in Mongolia from 1966.
</item 46>

<item 47>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 47>

<item 48>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 48>

<item 49>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 49>

<item 50>
Molotov–Ribbentrop Pact
By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to
central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states
would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could
justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition
of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled,
while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political
agreement.
</item 50>
=== END ITEM id=303c4a25873e0dbe ===
