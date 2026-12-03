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

=== ITEM id=d68148946ed601c4 ===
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
Allies of World War II
At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British
India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start
of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having
cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941
after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on
Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
</item 1>

<item 2>
Warsaw Pact
The strategy behind the formation of the Warsaw Pact was driven by the desire of the Soviet Union to dominate Central and Eastern Europe. This policy was driven
by ideological and geostrategic reasons. Ideologically, the Soviet Union arrogated the right to define socialism and communism and act as the leader of the
global socialist movement. A corollary to this idea was the necessity of intervention if a country appeared to be violating core socialist ideas and Communist
Party functions, which was explicitly stated in the Brezhnev Doctrine. Geostrategic principles also drove the Soviet Union to prevent invasion of its territory
by Western European powers.
</item 2>

<item 3>
Warsaw Pact
While the Warsaw Pact was established as a balance of power or counterweight to NATO, there was no direct confrontation between them. Instead, the conflict was
fought on an ideological basis. Both NATO and the Warsaw Pact led to the expansion of military forces and their integration into the respective blocs. The
Warsaw Pact's largest military engagement was Warsaw Pact invasion of Czechoslovakia (with the participation of all Pact nations except Romania and Albania).
The Pact failed to function when the Revolutions of 1989 spread through Eastern Europe, beginning with the Solidarity movement in Poland and its success in June
1989.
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
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 5>

<item 6>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 6>

<item 7>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 7>

<item 8>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 8>

<item 9>
Pacific War
In September 1940, Japan decided to cut China's only land line to the outside world by seizing Indochina, which was controlled at the time by Vichy France.
Japanese forces broke their agreement with the Vichy administration and fighting broke out, ending in a Japanese victory. On 27 September Japan signed a
military alliance with Germany and Italy, becoming one of the three Axis Powers. In practice, there was little coordination between Japan and Germany until
1944, by which time the U.S. was deciphering their secret diplomatic correspondence.
</item 9>

<item 10>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 10>

<item 11>
Great power
Over time, the relative power of these five nations fluctuated, which by the dawn of the 20th century had served to create an entirely different balance of
power. Some, such as the United Kingdom and Prussia (as the founder of the newly formed German state), experienced continued economic growth and political
power. Others, such as Russia and Austria-Hungary, stagnated. At the same time, other states were emerging and expanding in power, largely through the process
of industrialization. These countries seeking to attain great power status were: Italy after the Risorgimento, Japan after the Meiji Restoration, and the United
States after its civil war. By the dawn of the 20th century, the balance of world power had changed substantially since the Congress of Vienna. The Eight-Nation
Alliance was a belligerent alliance of eight nations against the Boxer Rebellion in China. It formed in 1900 and consisted of the five Congress powers plus
Italy, Japan, and the United States, representing the great powers at the beginning of 20th century.
</item 11>

<item 12>
Napoleon
The settlements at Tilsit gave Napoleon time to organize his empire. One of his major objectives became enforcing the Continental System against the British. He
decided to focus his attention on the Kingdom of Portugal, which consistently violated his trade prohibitions. After defeat in the War of the Oranges in 1801,
Portugal adopted a double-sided policy. At first, John VI agreed to close his ports to British trade. The situation changed dramatically after the
Franco-Spanish defeat at Trafalgar; John grew bolder and officially resumed diplomatic and trade relations with Britain.
</item 12>

<item 13>
Warsaw Pact
In 1956, following the declaration of the Imre Nagy government of withdrawal of Hungary from the Warsaw Pact, Soviet troops entered the country and removed the
government. Soviet forces crushed the nationwide revolt, leading to the death of an estimated 2,500 Hungarian citizens.
</item 13>

<item 14>
Molotov–Ribbentrop Pact
In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had
little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany.
Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler
had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the
east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
</item 14>

<item 15>
Potsdam Conference
The Potsdam Conference (German: Potsdamer Konferenz) was held at Cecilienhof, the home of Crown Prince Wilhelm, in Potsdam, occupied Germany, from 17 July to 2
August 1945. (In some older documents it is also referred to as the Berlin Conference of the Three Heads of Government of the USSR, USA and UK.) Participants
were the Soviet Union, the United Kingdom, and the United States. The three powers were represented by Communist Party General Secretary Joseph Stalin, Prime
Ministers Winston Churchill and, later, Clement Attlee, and President Harry S. Truman.
</item 15>

<item 16>
Gandhi–Irwin Pact
The Gandhi Irwin Pact was a political agreement signed by Mahatma Gandhi and the then Viceroy of India, Lord Irwin on 5 March 1931 before the second Round Table
Conference in London. Before this, the viceroy Lord Irwin announced in October 1929, a vague offer of 'dominion status' for India in an unspecified future and a
Round Table Conference to discuss a future constitution. The second round table conference which was held in 1931.
</item 16>

<item 17>
Molotov–Ribbentrop Pact
In response to the publication of the secret protocols and other secret German–Soviet relations documents in the State Department edition Nazi–Soviet Relations
(1948), Stalin published Falsifiers of History, which included the claim that, during the Pact's operation, Stalin rejected Hitler's claim to share in a
division of the world, without mentioning the Soviet offer to join the Axis. That version persisted, without exception, in historical studies, official
accounts, memoirs and textbooks published in the Soviet Union until the Soviet Union's dissolution.
</item 17>

<item 18>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 18>

<item 19>
Southern Europe
The Nazi regime under Adolf Hitler came to power in 1933, and along with Mussolini's Italy sought to gain control of the continent by the Second World War.
Following the Allied victory in the Second World War, Europe was divided by the Iron Curtain. The countries in Southeastern Europe were dominated by the Soviet
Union and became communist states. The major non-communist Southern European countries joined a US-led military alliance (NATO) and formed the European Economic
Community amongst themselves. The countries in the Soviet sphere of influence joined the military alliance known as the Warsaw Pact and the economic bloc called
Comecon. Yugoslavia was neutal.
</item 19>

<item 20>
Gamal Abdel Nasser
Simultaneous with Israel's February raid, the Baghdad Pact was formed between some regional allies of the UK. Nasser considered the Baghdad Pact a threat to his
efforts to eliminate British military influence in the Middle East, and a mechanism to undermine the Arab League and "perpetuate [Arab] subservience to Zionism
and [Western] imperialism". Nasser felt that if he was to maintain Egypt's regional leadership position he needed to acquire modern weaponry to arm his
military. When it became apparent to him that Western countries would not supply Egypt under acceptable financial and military terms, Nasser turned to the
Eastern Bloc and concluded a US$320,000,000 armaments agreement with Czechoslovakia on 27 September. Through the Czechoslovakian arms deal, the balance of power
between Egypt and Israel was more or less equalized and Nasser's role as the Arab leader defying the West was enhanced.
</item 20>

<item 21>
Modern history
The causes of World War I included many factors, including the conflicts and antagonisms of the four decades leading up to the war. The Triple Entente was the
name given to the loose alignment between the United Kingdom, France, and Russia after the signing of the Anglo-Russian Entente in 1907. The alignment of the
three powers, supplemented by various agreements with Japan, the United States, and Spain, constituted a powerful counterweight to the Triple Alliance of
Germany, Austria-Hungary, and Italy, the third having concluded an additional secret agreement with France effectively nullifying her Alliance commitments.
Militarism, alliances, imperialism, and nationalism played major roles in the conflict. The immediate origins of the war lay in the decisions taken by statesmen
and generals during the July Crisis of 1914, the spark (or casus belli) for which was the assassination of Archduke Franz Ferdinand of Austria.
</item 21>

<item 22>
Modern history
A series of international crises strained the League to its limits, the earliest being the invasion of Manchuria by Japan and the Abyssinian crisis of 1935/36
in which Italy invaded Abyssinia, one of the only free African nations at that time. The League tried to enforce economic sanctions upon Italy, but to no avail.
The incident highlighted French and British weakness, exemplified by their reluctance to alienate Italy and lose her as their ally. The limited actions taken by
the Western powers pushed Mussolini's Italy towards alliance with Hitler's Germany anyway. The Abyssinian war showed Hitler how weak the League was and
encouraged the remilitarization of the Rhineland in flagrant disregard of the Treaty of Versailles. This was the first in a series of provocative acts
culminating in the invasion of Poland in September 1939 and the beginning of the Second World War.
</item 22>

<item 23>
Great power
The victorious great powers also gained an acknowledgement of their status through permanent seats at the League of Nations Council, where they acted as a type
of executive body directing the Assembly of the League. However, the Council began with only four permanent members—the United Kingdom, France, Italy, and
Japan—because the United States, meant to be the fifth permanent member, left because the US Senate voted on 19 March 1920 against the ratification of the
Treaty of Versailles, thus preventing American participation in the League.
</item 23>

<item 24>
2005 NATO Headquarters summit
The 2005 NATO Headquarters summit was a NATO summit held in the NATO Headquarters, Brussels, Belgium on February 22, 2005. During this summit, NATO leaders
reaffirmed their support for building stability in the Balkans, Afghanistan and Iraq, and commit to strengthening the partnership between NATO and the European
Union.
</item 24>

<item 25>
NATO
The North Atlantic Treaty Organization (NATO / ˈneɪtoʊ /; French: Organisation du Traité de l'Atlantique Nord; OTAN), also called the North Atlantic Alliance,
is an intergovernmental military alliance between 29 North American and European countries. The organization implements the North Atlantic Treaty that was
signed on 4 April 1949. NATO constitutes a system of collective defence whereby its independent member states agree to mutual defence in response to an attack
by any external party. NATO's Headquarters are located in Haren, Brussels, Belgium, while the headquarters of Allied Command Operations is near Mons, Belgium.
</item 25>

<item 26>
Molotov–Ribbentrop Pact
On 22 August, one day after the talks broke down with France and Britain, Moscow revealed that Ribbentrop would visit Stalin the next day. This happened while
the Soviets were still negotiating with the British and French missions in Moscow. With the Western nations unwilling to accede to Soviet demands, Stalin
instead entered a secret Nazi–Soviet pact. On 24 August a 10-year non-aggression pact was signed with provisions that included: consultation, arbitration if
either party disagreed, neutrality if either went to war against a third power, no membership of a group "which is directly or indirectly aimed at the other".
</item 26>

<item 27>
Molotov–Ribbentrop Pact
By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to
central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states
would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could
justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition
of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled,
while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political
agreement.
</item 27>

<item 28>
Molotov–Ribbentrop Pact
The Molotov -- Ribbentrop Pact, also known as the Nazi -- Soviet Pact, the German -- Soviet Non-aggression Pact or the Nazi German - Soviet Pact of Aggression
(officially: Treaty of Non-aggression between Germany and the Union of Soviet Socialist Republics), was a neutrality pact between Nazi Germany and the Soviet
Union signed in Moscow on 23 August 1939 by foreign ministers Joachim von Ribbentrop and Vyacheslav Molotov, respectively. The pact was followed by the German -
Soviet Commercial Agreement in February 1940.
</item 28>

<item 29>
Molotov–Ribbentrop Pact
Soviet propaganda and representatives went to great lengths to minimize the importance of the fact that they had opposed and fought against the Nazis in various
ways for a decade prior to signing the Pact. Upon signing the pact, Molotov tried to reassure the Germans of his good intentions by commenting to journalists
that "fascism is a matter of taste". For its part, Nazi Germany also did a public volte-face regarding its virulent opposition to the Soviet Union, though
Hitler still viewed an attack on the Soviet Union as "inevitable".[citation needed]
</item 29>

<item 30>
Molotov–Ribbentrop Pact
In August 1940, the Soviet Union briefly suspended its deliveries under their commercial agreement after their relations were strained following disagreement
over policy in Romania, the Soviet war with Finland, Germany falling behind in its deliveries of goods under the pact and with Stalin worried that Hitler's war
with the West might end quickly after France signed an armistice. The suspension created significant resource problems for Germany. By the end of August,
relations improved again as the countries had redrawn the Hungarian and Romanian borders, settled some Bulgarian claims and Stalin was again convinced that
Germany would face a long war in the west with Britain's improvement in its air battle with Germany and the execution of an agreement between the United States
and Britain regarding destroyers and bases. However, in late August, Germany arranged its own occupation of Romania, targeting oil fields. The move raised
tensions with the Soviets, who responded that Germany was supposed to have consulted with the Soviet Union under Article III of the Molotov–Ribbentrop Pact.
</item 30>

<item 31>
Szlachta
On 3 May 1505 King Alexander I Jagiellon granted the Act of "Nihil novi nisi commune consensu" (Latin: "I accept nothing new except by common consent"). This
forbade the king to pass any new law without the consent of the representatives of the nobility, in Sejm and Senat assembled, and thus greatly strengthened the
nobility's political position. Basically, this act transferred legislative power from the king to the Sejm. This date commonly marks the beginning of the First
Rzeczpospolita, the period of a szlachta-run "Commonwealth".
</item 31>

<item 32>
Warsaw Pact
On 25 February 1991, the Pact was declared at an end at a meeting of defense and foreign ministers from the remaining member states meeting in Hungary. On 1
July 1991, the Czechoslovak President Václav Havel formally declared an end to the Warsaw Treaty Organization of Friendship, Co-operation, and Mutual Assistance
which had been established in 1955. The USSR itself was dissolved in December 1991.
</item 32>

<item 33>
Warsaw Pact
In July 1963 the Mongolian People's Republic asked to join the Warsaw Pact under Article 9 of the treaty. For this purpose a special protocol should have been
taken since the text of the treaty applied only to Europe. Due to the emerging Sino-Soviet split, Mongolia remained on observer status. Soviet stationing troops
were agreed to stay in Mongolia from 1966.
</item 33>

<item 34>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 34>

<item 35>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 35>

<item 36>
Kellogg–Briand Pact
The Kellogg–Briand Pact (or Pact of Paris, officially General Treaty for Renunciation of War as an Instrument of National Policy) is a 1928 international
agreement in which signatory states promised not to use war to resolve "disputes or conflicts of whatever nature or of whatever origin they may be, which may
arise among them". Parties failing to abide by this promise "should be denied of the benefits furnished by [the] treaty". It was signed by Germany, France, and
the United States on 27 August 1928, and by most other states soon after. Sponsored by France and the U.S., the Pact renounced the use of war and calls for the
peaceful settlement of disputes. Similar provisions were incorporated into the Charter of the United Nations and other treaties and it became a stepping-stone
to a more activist American policy. It is named after its authors, United States Secretary of State Frank B. Kellogg and French foreign minister Aristide
Briand. The pact was concluded outside the League of Nations and remains in effect.
</item 36>

<item 37>
Molotov–Ribbentrop Pact
The Molotov -- Ribbentrop Pact, also known as the Nazi -- Soviet Pact, the German -- Soviet Non-aggression Pact or the Nazi German -- Soviet Pact of Aggression
(officially: Treaty of Non-aggression between Germany and the Union of Soviet Socialist Republics), was a neutrality pact between Nazi Germany and the Soviet
Union signed in Moscow on 23 August 1939 by foreign ministers Joachim von Ribbentrop and Vyacheslav Molotov, respectively. The pact was followed by the German -
Soviet Commercial Agreement in February 1940.
</item 37>

<item 38>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 38>

<item 39>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 39>

<item 40>
Warsaw Pact
For 36 years, NATO and the Warsaw Pact never directly waged war against each other in Europe; the United States and the Soviet Union and their respective allies
implemented strategic policies aimed at the containment of each other in Europe, while working and fighting for influence within the wider Cold War on the
international stage.
</item 40>

<item 41>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 41>

<item 42>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 42>

<item 43>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 43>

<item 44>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 44>

<item 45>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 45>

<item 46>
Military history of Italy during World War II
On 10 June 1940, as the French government fled to Bordeaux during the German invasion, declaring Paris an open city, Mussolini felt the conflict would soon end
and declared war on Britain and France. As he said to the Army's Chief - of - Staff, Marshal Badoglio:
</item 46>

<item 47>
Warsaw
Warsaw remained the capital of the Polish–Lithuanian Commonwealth until 1796, when it was annexed by the Kingdom of Prussia to become the capital of the
province of South Prussia. Liberated by Napoleon's army in 1806, Warsaw was made the capital of the newly created Duchy of Warsaw. Following the Congress of
Vienna of 1815, Warsaw became the centre of the Congress Poland, a constitutional monarchy under a personal union with Imperial Russia. The Royal University of
Warsaw was established in 1816.
</item 47>

<item 48>
Molotov–Ribbentrop Pact
The stated clauses of the Nazi-Soviet non-aggression pact were a guarantee of non-belligerence by each party towards the other, and a written commitment that
neither party would ally itself to, or aid, an enemy of the other party. In addition to stipulations of non-aggression, the treaty included a secret protocol
that divided territories of Romania, Poland, Lithuania, Latvia, Estonia, and Finland into German and Soviet "spheres of influence", anticipating potential
"territorial and political rearrangements" of these countries. Thereafter, Germany invaded Poland on 1 September 1939. After the Soviet–Japanese ceasefire
agreement took effect on 16 September, Stalin ordered his own invasion of Poland on 17 September. Part of southeastern (Karelia) and Salla region in Finland
were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania, and parts of Romania (Bessarabia,
Northern Bukovina, and the Hertza region). Concern about ethnic Ukrainians and Belarusians had been proffered as justification for the Soviet invasion of
Poland.
</item 48>

<item 49>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 49>

<item 50>
Member states of NATO
NATO has added new members seven times since its founding in 1949, and since 2017 NATO has had 29 members. Twelve countries were part of the founding of NATO:
Belgium, Canada, Denmark, France, Iceland, Italy, Luxembourg, the Netherlands, Norway, Portugal, the United Kingdom, and the United States. In 1952, Greece and
Turkey became members of the Alliance, joined later by West Germany (in 1955) and Spain (in 1982). In 1990, with the reunification of Germany, NATO grew to
include the former country of East Germany. Between 1994 and 1997, wider forums for regional cooperation between NATO and its neighbors were set up, including
the Partnership for Peace, the Mediterranean Dialogue initiative and the Euro - Atlantic Partnership Council. In 1997, three former Warsaw Pact countries,
Hungary, the Czech Republic, and Poland, were invited to join NATO. After this fourth enlargement in 1999, the Vilnius group of The Baltics and seven East
European countries formed in May 2000 to cooperate and lobby for further NATO membership.
</item 50>
=== END ITEM id=d68148946ed601c4 ===

=== ITEM id=c095dbb93eb11cb8 ===
Gold sentences and facts:
Sentence 0: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions from him.
  Fact 0.0: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407.
  Fact 0.1: Norbu writes that the Yongle Emperor showed an enormous amount of deference towards Deshin Shekpa.
  Fact 0.2: Norbu writes that this deference followed the tradition of Mongol emperors and their reverence for the Sakya lamas.
  Fact 0.3: The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa.
  Fact 0.4: The Yongle Emperor did not require the Karmapa to kowtow like a tributary vassal.
  Fact 0.5: According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left.
  Fact 0.6: According to Karma Thinley, the emperor gave the Karmapa a higher throne than his own.
  Fact 0.7: Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama.
  Fact 0.8: Rossabi and others write that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions from Phagpa.
Sentence 1: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the Karmapa:
  Fact 1.0: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449).
  Fact 1.1: The edict was addressed to the Karmapa in 1445.
  Fact 1.2: The edict was written after the Karmapa's agent had brought holy relics to the Ming court.
  Fact 1.3: Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the Karmapa.
Sentence 2: Nanjing is one of the most beautiful cities of mainland China with lush green parks, natural scenic lakes, small mountains, historical buildings and monuments, relics and much more, which attracts thousands of tourists every year.
  Fact 2.0: Nanjing is one of the most beautiful cities of mainland China.
  Fact 2.1: Nanjing has lush green parks, natural scenic lakes, small mountains, historical buildings and monuments, relics and much more.
  Fact 2.2: Nanjing attracts thousands of tourists every year.

Retrieved items:
<item 1>
Sino-Tibetan relations during the Ming dynasty
A. Tom Grunfeld says that Tsongkhapa claimed ill health in his refusal to appear at the Ming court, while Rossabi adds that Tsongkhapa cited the "length and
arduousness of the journey" to China as another reason not to make an appearance. This first request by the Ming was made in 1407, but the Ming court sent
another embassy in 1413, this one led by the eunuch Hou Xian (候顯; fl. 1403–1427), which was again refused by Tsongkhapa. Rossabi writes that Tsongkhapa did not
want to entirely alienate the Ming court, so he sent his disciple Chosrje Shākya Yeshes to Nanjing in 1414 on his behalf, and upon his arrival in 1415 the
Yongle Emperor bestowed upon him the title of "State Teacher"—the same title earlier awarded the Phagmodrupa ruler of Tibet. The Xuande Emperor (r.
</item 1>

<item 2>
Sino-Tibetan relations during the Ming dynasty
Throughout the following month, the Yongle Emperor and his court showered the Karmapa with presents. At Linggu Temple in Nanjing, he presided over the religious
ceremonies for the Yongle Emperor's deceased parents, while twenty-two days of his stay were marked by religious miracles that were recorded in five languages
on a gigantic scroll that bore the Emperor's seal. During his stay in Nanjing, Deshin Shekpa was bestowed the title "Great Treasure Prince of Dharma" by the
Yongle Emperor. Elliot Sperling asserts that the Yongle Emperor, in bestowing Deshin Shekpa with the title of "King" and praising his mystical abilities and
miracles, was trying to build an alliance with the Karmapa as the Mongols had with the Sakya lamas, but Deshin Shekpa rejected the Yongle Emperor's offer. In
fact, this was the same title that Kublai Khan had offered the Sakya Phagpa lama, but Deshin Shekpa persuaded the Yongle Emperor to grant the title to religious
leaders of other Tibetan Buddhist sects.
</item 2>

<item 3>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 3>

<item 4>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 4>

<item 5>
Nanjing
A monument to the huge human cost of some of the gigantic construction projects of the early Ming dynasty is the Yangshan Quarry (located some 15–20 km (9–12
mi) east of the walled city and Ming Xiaoling mausoleum), where a gigantic stele, cut on the orders of the Yongle Emperor, lies abandoned, just as it was left
600 years ago when it was understood it was impossible to move or complete it.
</item 5>

<item 6>
Nanjing
Instead, Nanjing, as a popular tourist destination, hosts a series of government-organised events throughout the year. The annual International Plum Blossom
Festival held in Plum Blossom Hill, the largest plum collection in China, attracts thousands of tourists both domestically and internationally. Other events
include Nanjing Baima Peach Blossom and Kite Festival, Jiangxin Zhou Fruit Festival and Linggu Temple Sweet Osmanthus Festival.
</item 6>

<item 7>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 7>

<item 8>
Sino-Tibetan relations during the Ming dynasty
As evident in his imperial edicts, the Hongwu Emperor was well aware of the Buddhist link between Tibet and China and wanted to foster it. Rolpe Dorje, 4th
Karmapa Lama (1340–1383) rejected the Hongwu Emperor's invitation, although he did send some disciples as envoys to the court in Nanjing. The Hongwu Emperor
also entrusted his guru Zongluo, one of many Buddhist monks at court, to head a religious mission into Tibet in 1378–1382 in order to obtain Buddhist texts.
</item 8>

<item 9>
History of the Ming dynasty
After lying dormant and dilapidated for decades, the Grand Canal was restored under the Yongle Emperor's rule from 1411 -- 1415. The impetus for restoring the
canal was to solve the perennial problem of shipping grain north to Beijing. Shipping the annual 4,000,000 shi (one shi is equal to 107 liters) was made
difficult with an inefficient system of shipping grain through the East China Sea or by several different inland canals that necessitated the transferring of
grain onto several different barge types in the process, including shallow and deep - water barges. William Atwell quotes Ming dynasty sources that state the
amount of collected tax grain was actually 30 million shi (93 million bushels), much larger than what Brook notes. The Yongle Emperor commissioned some 165,000
workers to dredge the canal bed in western Shandong and built a series of fifteen canal locks. The reopening of the Grand Canal had implications for Nanjing as
well, as it was surpassed by the well - positioned city of Suzhou as the paramount commercial center of China.
</item 9>

<item 10>
Sino-Tibetan relations during the Ming dynasty
Shih-Shan Henry Tsai writes that the Yongle Emperor sent his eunuch Yang Sanbao into Tibet in 1413 to gain the allegiance of various Tibetan princes, while the
Yongle Emperor paid a small fortune in return gifts for tributes in order to maintain the loyalty of neighboring vassal states such as Nepal and Tibet. However,
Van Praag states that Tibetan rulers upheld their own separate relations with the kingdoms of Nepal and Kashmir, and at times "engaged in armed confrontation
with them."
</item 10>

<item 11>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 11>

<item 12>
Sino-Tibetan relations during the Ming dynasty
The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written
after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the
Karmapa:
</item 12>

<item 13>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 13>

<item 14>
Sino-Tibetan relations during the Ming dynasty
The Ming dynasty granted titles to lamas of schools such as the Karmapa Kargyu, but the latter had previously declined Mongol invitations to receive titles.
When the Ming Yongle Emperor invited Je Tsongkhapa (1357–1419), founder of the Gelug school, to come to the Ming court and pay tribute, the latter declined.
Wang and Nyima write that this was due to old age and physical weakness, and also because of efforts being made to build three major monasteries. Chen Qingying
states that Tsongkhapa wrote a letter to decline the Emperor's invitation, and in this reply, Tsongkhapa wrote:
</item 14>

<item 15>
Sino-Tibetan relations during the Ming dynasty
During the reign of the Jiajing Emperor (r. 1521–1567), the native Chinese ideology of Daoism was fully sponsored at the Ming court, while Tibetan Vajrayana and
even Chinese Buddhism were ignored or suppressed. Even the History of Ming states that the Tibetan lamas discontinued their trips to Ming China and its court at
this point. Grand Secretary Yang Tinghe under Jiajing was determined to break the eunuch influence at court which typified the Zhengde era, an example being the
costly escort of the eunuch Liu Yun as described above in his failed mission to Tibet. The court eunuchs were in favor of expanding and building new commercial
ties with foreign countries such as Portugal, which Zhengde deemed permissible since he had an affinity for foreign and exotic people.
</item 15>

<item 16>
Nanjing
Both the Qing viceroy and the Taiping king resided in buildings that would later be known as the Presidential Palace. When Qing forces led by Zeng Guofan retook
the city in 1864, a massive slaughter occurred in the city with over 100,000 estimated to have committed suicide or fought to the death. Since the Taiping
Rebellion began, Qing forces allowed no rebels speaking its dialect to surrender. This policy of mass murder of civilians occurred in Nanjing.
</item 16>

<item 17>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 17>

<item 18>
Nanjing
Nanjing is one of the most beautiful cities of mainland China with lush green parks, natural scenic lakes, small mountains, historical buildings and monuments,
relics and much more, which attracts thousands of tourists every year.
</item 18>

<item 19>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 19>

<item 20>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 20>
=== END ITEM id=c095dbb93eb11cb8 ===

=== ITEM id=1bac67acbe340fa2 ===
Gold sentences and facts:
Sentence 0: Ten High is a brand of American whiskey first introduced in the 1930s by Hiram Walker & Sons, now produced by the Barton Brands division of the Sazerac Company. The name "Ten High" refers to a barrel storage location at least ten ricks high, as barrels in the upper part of the aging warehouse mature faster. Although the brand name evoked this storage method, the manufacturer did not actually promise that the brand was from barrels aged in such locations.
  Fact 0.0: Ten High is a brand of American whiskey.
  Fact 0.1: Ten High was first introduced in the 1930s.
  Fact 0.2: Ten High was first introduced by Hiram Walker & Sons.
  Fact 0.3: Ten High is now produced by the Barton Brands division of the Sazerac Company.
  Fact 0.4: The name Ten High refers to a barrel storage location at least ten ricks high.
  Fact 0.5: Barrels in the upper part of the aging warehouse mature faster.
  Fact 0.6: The brand name Ten High evoked the barrel storage method.
  Fact 0.7: The manufacturer did not actually promise that the Ten High brand was from barrels aged in such locations.
Sentence 1: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 1.0: Brazilians of at least partial African heritage make up a large percentage of the population of Brazil.
  Fact 1.1: Few blacks in Brazil have been elected as politicians.
  Fact 1.2: The city of Salvador, Bahia is 80% people of color.
  Fact 1.3: Voters in Salvador, Bahia have not elected a mayor of color.
  Fact 1.4: Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement.
  Fact 1.5: The Voting Rights Act of 1965 protected the franchise for minorities.
  Fact 1.6: Blacks in the South regained the power to vote for the first time since the turn of the 20th century.
  Fact 1.7: New Orleans elected its first black mayor in the 1970s.
  Fact 1.8: New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
Sentence 2: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its original main ingredient. The drink is most traditionally a combination of
  Fact 2.0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail.
  Fact 2.1: The Sazerac is named for the Sazerac de Forge et Fils brand of cognac brandy.
  Fact 2.2: The Sazerac de Forge et Fils cognac brandy served as the Sazerac's original main ingredient.
  Fact 2.3: The Sazerac drink is most traditionally a combination of (the sentence ends here).

Retrieved items:
<item 1>
Richmond, Virginia
Richmond city government consists of a city council with representatives from nine districts serving in a legislative and oversight capacity, as well as a
popularly elected, at-large mayor serving as head of the executive branch. Citizens in each of the nine districts elect one council representative each to serve
a four-year term. Beginning with the November 2008 election Council terms was lengthened to 4 years. The city council elects from among its members one member
to serve as Council President and one to serve as Council Vice President. The city council meets at City Hall, located at 900 E. Broad St., 2nd Floor, on the
second and fourth Mondays of every month, except August.
</item 1>

<item 2>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 2>

<item 3>
Ten High
Ten High is a brand of American whiskey first introduced in the 1930s by Hiram Walker & Sons, now produced by the Barton Brands division of the Sazerac Company.
The name "Ten High" refers to a barrel storage location at least ten ricks high, as barrels in the upper part of the aging warehouse mature faster. Although the
brand name evoked this storage method, the manufacturer did not actually promise that the brand was from barrels aged in such locations.
</item 3>

<item 4>
Mayor of Jersey City, New Jersey
The Mayor of the City of Jersey City is the head of the executive branch of government of Jersey City, New Jersey, United States. The mayor has the duty to
enforce the municipal charter and ordinances; prepare the annual budget; appoint deputy mayors, department heads, and aides; and approve or veto ordinances
passed by the City Council. The mayor is popularly elected in a nonpartisan general election. The office is held for a four - year term without term limits,
although the current term is a four - and - a-half - year term, due to a change in election dates.
</item 4>

<item 5>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 5>

<item 6>
E. Denise Simmons
E. Denise Simmons is the former mayor of Cambridge, Massachusetts, having served her first mayoral term during the 2008–2009 term and she was the first openly
lesbian African-American mayor in the United States. The previous mayor of Cambridge, Kenneth Reeves, was the first openly gay African-American mayor in the
United States. As Cambridge mayor, Simmons served as head of the city's legislative body—while the non-elected city manager serves as the city's chief executive
officer.
</item 6>

<item 7>
2016 London mayoral election
This was the first election to not feature either of the two previous holders of the office, Ken Livingstone and Boris Johnson, who had run against each other
in 2008 and 2012. Johnson, as incumbent mayor, had chosen not to stand for re-election for a third term in office, having been elected as the Conservative Party
MP for Uxbridge and South Ruislip at the 2015 general election. The campaign was dominated by the personal battle between Goldsmith and Khan, and their
contrasting class and ethnic backgrounds. Through his victory, Khan became the second Labour Party Mayor of London after Livingstone, and the first Muslim mayor
of a European Union capital city.
</item 7>

<item 8>
Detroit
Beginning with its incorporation in 1802, Detroit has had a total of 74 mayors. Detroit's last mayor from the Republican Party was Louis Miriani, who served
from 1957 to 1962. In 1973, the city elected its first black mayor, Coleman Young. Despite development efforts, his combative style during his five terms in
office was not well received by many suburban residents. Mayor Dennis Archer, a former Michigan Supreme Court Justice, refocused the city's attention on
redevelopment with a plan to permit three casinos downtown. By 2008, three major casino resort hotels established operations in the city.
</item 8>

<item 9>
New York City
The present mayor is Bill de Blasio, the first Democrat since 1993. He was elected in 2013 with over 73% of the vote, and assumed office on January 1, 2014.
</item 9>

<item 10>
Auckland
In October 2010, Manukau City mayor Len Brown was elected mayor of the amalgamated Auckland Council. He was re-elected for a second term in October 2013. Brown
did not stand for re-election in the 2016 mayoral election, and was succeeded by successful candidate Phil Goff in October 2016. Twenty councillors make up the
remainder of the Auckland Council governing body, elected from thirteen electoral wards.
</item 10>
=== END ITEM id=1bac67acbe340fa2 ===

=== ITEM id=a602b7c41bf457ff ===
Gold sentences and facts:
Sentence 0: São José dos Campos (, meaning Saint Joseph of the Fields) is a major city and the seat of the municipality of the same name in the state of São Paulo, Brazil. One of the leading industrial and research centers with emphasis in aerospace sciences in Latin America, the city is located in the Paraíba Valley, between the two most active production and consumption regions in the country, São Paulo ( from the city) and Rio de Janeiro (). It is the main city of the Metropolitan Region of Vale do Paraíba e Litoral Norte. A native of São José dos Campos is called a "joseense" ().
  Fact 0.0: São José dos Campos means Saint Joseph of the Fields.
  Fact 0.1: São José dos Campos is a major city.
  Fact 0.2: São José dos Campos is the seat of the municipality of the same name in the state of São Paulo, Brazil.
  Fact 0.3: São José dos Campos is one of the leading industrial and research centers, with emphasis in aerospace sciences, in Latin America.
  Fact 0.4: São José dos Campos is located in the Paraíba Valley.
  Fact 0.5: São José dos Campos is located between the two most active production and consumption regions in the country, São Paulo and Rio de Janeiro.
  Fact 0.6: São José dos Campos is the main city of the Metropolitan Region of Vale do Paraíba e Litoral Norte.
  Fact 0.7: A native of São José dos Campos is called a "joseense".
Sentence 1: The Sisters of Saint Joseph of Nazareth, also called simply the Sisters of St Joseph or Josephites ("Black Josephites"), are a religious congregation who have their main centre in Whanganui, New Zealand. The congregation was a member of the Federation of the Sisters of St. Joseph which disbanded in 2013. The Sisters of St Joseph Whanganui received the Decree of Fusion with the Sisters of St Joseph of the Sacred Heart on 22 February 2013.
  Fact 1.0: The Sisters of Saint Joseph of Nazareth, also called the Sisters of St Joseph or Josephites ("Black Josephites"), are a religious congregation.
  Fact 1.1: The Sisters of Saint Joseph of Nazareth have their main centre in Whanganui, New Zealand.
  Fact 1.2: The Sisters of Saint Joseph of Nazareth were a member of the Federation of the Sisters of St. Joseph.
  Fact 1.3: The Federation of the Sisters of St. Joseph disbanded in 2013.
  Fact 1.4: The Sisters of St Joseph Whanganui received the Decree of Fusion with the Sisters of St Joseph of the Sacred Heart on 22 February 2013.

Retrieved items:
<item 1>
Tancredo Neves, Santa Maria
Tancredo Neves ("Tancredo Neves - Brazilian President") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in west Santa Maria.
</item 1>

<item 2>
Frank Campos
Born in Havana, Campos played in organized baseball for nine seasons (1944–1945; 1948–1954). He made his debut with Washington after winning the 1951 batting
championship of the Class B Tri-State League, batting .368 with 177 hits. In his debut game for the Senators on September 11, 1951, Campos doubled in his first
MLB at bat off Howie Judson of the Chicago White Sox. He continued his hot streak by racking up four multi-hit games in his next seven Major League appearances,
and batted .423 with 11 hits in 26 at bats during his September trial.
</item 2>

<item 3>
São José dos Quatro Marcos
São José dos Quatro Marcos is a municipality in the state of Mato Grosso in the Central-West Region of Brazil.
</item 3>

<item 4>
Campestre do Menino Deus
Campestre do Menino Deus ("Campestral of Child God") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in north Santa Maria.
</item 4>

<item 5>
Juca de Oliveira
Juca de Oliveira (born José de Oliveira Santos; March 16, 1935 in Itapira, São Paulo, Brazil) is a Brazilian actor.
</item 5>

<item 6>
José Antunes Sobrinho
Brasília has also been the focus of modern-day literature. Published in 2008, The World In Grey: Dom Bosco's Prophecy, by author Ryan J. Lucero, tells an
apocalypticle story based on the famous prophecy from the late 19th century by the Italian saint Don Bosco. According to Don Bosco's prophecy: "Between
parallels 15 and 20, around a lake which shall be formed; A great civilization will thrive, and that will be the Promised Land." Brasília lies between the
parallels 15° S and 20° S, where an artificial lake (Paranoá Lake) was formed. Don Bosco is Brasília's patron saint.
</item 6>

<item 7>
São José dos Campos
São José dos Campos (, meaning Saint Joseph of the Fields) is a major city and the seat of the municipality of the same name in the state of São Paulo, Brazil.
One of the leading industrial and research centers with emphasis in aerospace sciences in Latin America, the city is located in the Paraíba Valley, between the
two most active production and consumption regions in the country, São Paulo ( from the city) and Rio de Janeiro (). It is the main city of the Metropolitan
Region of Vale do Paraíba e Litoral Norte. A native of São José dos Campos is called a "joseense" ().
</item 7>

<item 8>
São José do Mantimento
São José do Mantimento is a Brazilian municipality located in the state of Minas Gerais. The city belongs to the mesoregion of Zona da Mata and to the
microregion of Manhuaçu.
</item 8>

<item 9>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 9>

<item 10>
Santiago de Cassurrães e Póvoa de Cervães
Santiago de Cassurrães e Póvoa de Cervães is a civil parish in the municipality of Mangualde, Portugal. It was formed in 2013 by the merger of the former
parishes Santiago de Cassurrães and Póvoa de Cervães. The population in 2011 was 1,414, in an area of 30.03 km².
</item 10>
=== END ITEM id=a602b7c41bf457ff ===
