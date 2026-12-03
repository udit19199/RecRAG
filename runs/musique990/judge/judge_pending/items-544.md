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

This file has 7 items.

=== ITEM id=c70dd566c20d7afa ===
Gold sentences and facts:
Sentence 0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 0.0: Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015.
  Fact 0.1: Republicans had not controlled the Senate since January 2007.
  Fact 0.2: Republicans had needed a net gain of at least six seats to obtain a Senate majority.
  Fact 0.3: Republicans held all of their Senate seats.
  Fact 0.4: Republicans gained nine Democratic-held seats.
  Fact 0.5: Republicans defeated five Democratic incumbents.
Sentence 1: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the 109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the 71st Congress of 1929 -- 1931.
  Fact 1.0: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government.
  Fact 1.1: The 114th Congress was composed of the United States Senate and the United States House of Representatives.
  Fact 1.2: The 114th Congress met in Washington, D.C. from January 3, 2015, to January 3, 2017.
  Fact 1.3: The 114th Congress met during the final two full years of Barack Obama's presidency.
  Fact 1.4: The 2014 elections gave the Republicans control of the Senate, and of both houses of Congress, for the first time since the 109th Congress.
  Fact 1.5: The 114th Congress had 248 seats in the House of Representatives.
  Fact 1.6: The 114th Congress had 54 seats in the Senate.
  Fact 1.7: The 114th Congress began with the largest Republican majority since the 71st Congress of 1929 to 1931.
Sentence 2: The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster, requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin their duties.
  Fact 2.0: The heads of the executive departments and all other federal agency heads are nominated by the President.
  Fact 2.1: The nominated heads are presented to the Senate for confirmation or rejection by a simple majority.
  Fact 2.2: Before the use of the nuclear option during the 113th US Congress, nominees could be blocked by filibuster.
  Fact 2.3: Before the nuclear option, a filibuster required cloture to be invoked by a supermajority to further consideration.
  Fact 2.4: If approved, the heads receive their commission scroll, are sworn in, and then begin their duties.

Retrieved items:
<item 1>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 1>

<item 2>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 2>

<item 3>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 3>

<item 4>
Party leaders of the United States House of Representatives
The style and role of any minority leader is influenced by a variety of elements, including personality and contextual factors, such as the size and cohesion of
the minority party, whether his or her party controls the White House, the general political climate in the House, and the controversy that is sometimes
associated with the legislative agenda. Despite the variability of these factors, there are a number of institutional obligations associated with this position.
Many of these assignments or roles are spelled out in the House rule book. Others have devolved upon the position in other ways. To be sure, the minority leader
is provided with extra staff resources—beyond those accorded him or her as a Representative—to assist in carrying out diverse leadership functions. Worth
emphasis is that there are limits on the institutional role of the minority leader, because the majority party exercises disproportionate influence over the
agenda, partisan ratios on committees, staff resources, administrative operations, and the day-to-day schedule and management of floor activities.
</item 4>

<item 5>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 5>

<item 6>
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 6>

<item 7>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 7>

<item 8>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 8>

<item 9>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 9>

<item 10>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 10>

<item 11>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 11>

<item 12>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 12>

<item 13>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 13>

<item 14>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 14>

<item 15>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 15>

<item 16>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 16>

<item 17>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 17>

<item 18>
Dwight D. Eisenhower
As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses,
Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP.
Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive
Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect
progressivism or I won't be with them anymore."
</item 18>

<item 19>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 19>

<item 20>
New Deal
By 1936, the term ``liberal ''typically was used for supporters of the New Deal and`` conservative'' for its opponents. From 1934 to 1938, Roosevelt was
assisted in his endeavors by a ``pro-spender ''majority in Congress (drawn from two - party, competitive, non-machine, progressive and left party districts). In
the 1938 midterm election, Roosevelt and his liberal supporters lost control of Congress to the bipartisan conservative coalition. Many historians distinguish
between a`` First New Deal'' (1933 -- 1934) and a ``Second New Deal ''(1935 -- 1938), with the second one more liberal and more controversial.
</item 20>
=== END ITEM id=c70dd566c20d7afa ===

=== ITEM id=19b99f3762f55420 ===
Gold sentences and facts:
Sentence 0: Arna Selznick is a Canadian director and artist, known for directing Nelvana's 1985 animated film "The Care Bears Movie". Arna owns and operates a studio called Dancingmonkeys with her husband/partner John van Bruggen.
  Fact 0.0: Arna Selznick is a Canadian director and artist.
  Fact 0.1: Arna Selznick is known for directing Nelvana's 1985 animated film 'The Care Bears Movie'.
  Fact 0.2: Arna Selznick owns and operates a studio called Dancingmonkeys.
  Fact 0.3: Arna Selznick operates Dancingmonkeys with her husband/partner John van Bruggen.
Sentence 1: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 1.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 1.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 1.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 1.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 1.4: The TTC managed the station directly until July 8, 2012.
  Fact 1.5: On July 8, 2012, the station was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually.
  Fact 1.6: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 1.7: The Gray Coach Terminal is an Art Deco style terminal.
  Fact 1.8: The Gray Coach Terminal was home base for Gray Coach, an interurban bus service then owned by the TTC.
  Fact 1.9: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.
Sentence 2: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
  Fact 2.0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville.
  Fact 2.1: Turner previously taught for Max the Mutt Animation School in Toronto.
  Fact 2.2: Turner will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.

Retrieved items:
<item 1>
Dancing Trees
Dancing Trees (Partners in Crime) is a Canadian drama thriller film directed by Anne Wheeler and written by Joseph Nasser. Its cast features Brooke Burns, Katie
Boland and Amanda Tapping.
</item 1>

<item 2>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 2>

<item 3>
New York City
New York City's public bus fleet is the largest in North America, and the Port Authority Bus Terminal, the main intercity bus terminal of the city, serves 7,000
buses and 200,000 commuters daily, making it the busiest bus station in the world.
</item 3>

<item 4>
Arna Selznick
Arna Selznick is a Canadian director and artist, known for directing Nelvana's 1985 animated film "The Care Bears Movie". Arna owns and operates a studio called
Dancingmonkeys with her husband/partner John van Bruggen.
</item 4>

<item 5>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 5>

<item 6>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 6>

<item 7>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 7>

<item 8>
Martha Graham Center of Contemporary Dance
Martha Graham Center of Contemporary Dance is located in New York City and is the headquarters to the Martha Graham School of Contemporary Dance and the Martha
Graham Dance Company, which is the oldest continually performing dance company in the world. The School is focused on teaching Graham's technique; some of its
faculty were trained by Graham herself.
</item 8>

<item 9>
Stansted Transit
Stansted Transit Buses Ltd was a bus operating company based in Braintree, with an outstation at Saffron Walden, United Kingdom.
</item 9>

<item 10>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 10>
=== END ITEM id=19b99f3762f55420 ===

=== ITEM id=6222d435523158ef ===
Gold sentences and facts:
Sentence 0: The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from, and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
  Fact 0.0: The Navy SEALs, also called Sea, Air, and Land Teams, are the U.S. Navy's primary special operations force.
  Fact 0.1: The Navy SEALs are a component of the Naval Special Warfare Command.
  Fact 0.2: The Navy SEALs are commonly abbreviated from Sea, Air, and Land Teams.
Sentence 1: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the 1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
  Fact 1.0: A main function of the Navy SEALs is conducting small-unit maritime military operations.
  Fact 1.1: These operations originate from and return to a river, ocean, swamp, delta, or coastline.
Sentence 2: USS "Tarawa" (CV/CVA/CVS-40, AVT-12) was one of 24 s built during and shortly after World War II for the United States Navy. The ship was the first US Navy ship to bear the name, and was named for the bloody 1943 Battle of Tarawa. "Tarawa" was commissioned in December 1945, too late to serve in World War II. After serving a short time in the Far East, she was decommissioned in 1949. She was soon recommissioned after the Korean War began, serving in the Atlantic as a replacement for carriers sent to Korea. In the early 1950s, she was redesignated an attack carrier (CVA) and then an antisubmarine warfare carrier (CVS). Except for one tour in the Far East, she spent her entire second career operating in the Atlantic and Caribbean. Consequently, "Tarawa" was the only ship of her class to never see combat action.
  Fact 2.0: The Navy SEALs are trained to operate in all environments.
  Fact 2.1: The environments are sea, air, and land, for which the Navy SEALs are named.

Retrieved items:
<item 1>
USS Kane (DD-235)
USS "Kane" (DD-235/APD-18) was a "Clemson"-class destroyer in the United States Navy during World War II. She was the first ship named for Elisha Kent Kane.
</item 1>

<item 2>
HMS Seal (1897)
HMS "Seal" was a B-class torpedo boat destroyer of the British Royal Navy. She was completed by Laird, Son & Company, Birkenhead, in 1897.
</item 2>

<item 3>
United States Navy SEALs
The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a
component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from,
and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
</item 3>

<item 4>
USS Tarawa (CV-40)
USS "Tarawa" (CV/CVA/CVS-40, AVT-12) was one of 24 s built during and shortly after World War II for the United States Navy. The ship was the first US Navy ship
to bear the name, and was named for the bloody 1943 Battle of Tarawa. "Tarawa" was commissioned in December 1945, too late to serve in World War II. After
serving a short time in the Far East, she was decommissioned in 1949. She was soon recommissioned after the Korean War began, serving in the Atlantic as a
replacement for carriers sent to Korea. In the early 1950s, she was redesignated an attack carrier (CVA) and then an antisubmarine warfare carrier (CVS). Except
for one tour in the Far East, she spent her entire second career operating in the Atlantic and Caribbean. Consequently, "Tarawa" was the only ship of her class
to never see combat action.
</item 4>

<item 5>
USS Balch (DD-363)
USS "Balch" (DD-363) was a "Porter"-class destroyer in the United States Navy. She is named for Admiral George Beall Balch.
</item 5>

<item 6>
USS Mahan (DDG-42)
USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The
ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife
of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated
DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
</item 6>

<item 7>
United States Navy SEALs
The Navy needed to determine its role within the special operations arena. In March 1961, Admiral Arleigh Burke, the Chief of Naval Operations, recommended the
establishment of guerrilla and counter-guerrilla units. These units would be able to operate from sea, air or land. This was the beginning of the Navy SEALs.
All SEALs came from the Navy's Underwater Demolition Teams, who had already gained extensive experience in commando warfare in Korea; however, the Underwater
Demolition Teams were still necessary to the Navy's amphibious force.
</item 7>

<item 8>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 8>

<item 9>
List of destroyer classes of the United States Navy
The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer
leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the
1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah
of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
</item 9>

<item 10>
List of destroyer classes of the Royal Navy
This is a list of destroyer classes of the Royal Navy of the United Kingdom, organised chronologically by entry into service.
</item 10>
=== END ITEM id=6222d435523158ef ===

=== ITEM id=436bbdbd2944c18a ===
Gold sentences and facts:
Sentence 0: While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
  Fact 0.0: While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists.
  Fact 0.1: Throughout this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become successful thanks to a ballad heavy sound.
  Fact 0.2: Much as some hot AC and modern rock artists have crossed over into each other, soft AC has crossed with country music in this decade.
  Fact 0.3: Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
Sentence 1: Closer is the second studio album by vocalist Josh Groban, released in November 2003. Much like his first studio album, half of this album's songs are sung in English, with the remainder sung in various other languages (Italian, Spanish and French). "Closer" was the top selling classical album of the 2000s in the US, according to Nielsen SoundScan.
  Fact 1.0: 'Closer' is the second studio album by vocalist Josh Groban, released in November 2003.
  Fact 1.1: Much like his first studio album, half of the songs on 'Closer' are sung in English.
  Fact 1.2: The remainder of the songs on 'Closer' are sung in various other languages (Italian, Spanish and French).
  Fact 1.3: 'Closer' was the top selling classical album of the 2000s in the US, according to Nielsen SoundScan.

Retrieved items:
<item 1>
Adult contemporary music
While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout
this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become
successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with
country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
</item 1>

<item 2>
Adult contemporary music
In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger
resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth
jazz and soft AC stations.
</item 2>

<item 3>
Adult contemporary music
One big impetus for the development of the AC radio format was that, when rock and roll music first became popular in the mid-1950s, many more conservative
radio stations wanted to continue to play current hit songs while shying away from rock. These middle of the road (or "MOR") stations also frequently included
older, pre-rock-era adult standards and big band titles to further appeal to adult listeners who had grown up with those songs.
</item 3>

<item 4>
Adult contemporary music
AC radio stations may play mainstream music, but they will exclude hip hop, dance tracks, hard rock, and some forms of teen pop, as they are less popular
amongst the target demographic of these radio stations, which is intended for an adult audience. AC radio often targets the 25–44 age group, the demographic
that has received the most attention from advertisers since the 1960s. A common practice in recent years is that many adult contemporary stations play less
newer music because they also give ample airtime to hits of the past, so the de-emphasis on new songs slows the progression of the AC chart.
</item 4>

<item 5>
Adult contemporary music
Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and
the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned
WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as
Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground
listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully
monetize the format and provide the foundation for financial success enjoyed to this day
</item 5>

<item 6>
Adult contemporary music
A notable pattern that developed during the 2000s and 2010s has been for certain pop songs to have lengthy runs on AC charts, even after the songs have fallen
off the Hot 100. Adrian Moreira, senior vice president for adult music for RCA Music Group, said, "We've seen a fairly tidal shift in what AC will play". Rather
than emphasizing older songs, adult contemporary was playing many of the same songs as top 40 and adult top 40, but only after the hits had become established.
An article on MTV's website by Corey Moss describes this trend: "In other words, AC stations are where pop songs go to die a very long death. Or, to optimists,
to get a second life."
</item 6>

<item 7>
All That Echoes
All That Echoes is the sixth studio album by American singer-songwriter Josh Groban, produced by Rob Cavallo. The album debuted at number one on the "Billboard"
200, selling 145,000 copies in its first week. The album has sold 532,000 copies in the United States as of April 2015.
</item 7>

<item 8>
Adult contemporary music
Artists contributing to this format include mainly soft rock/pop singers such as, Andy Williams, Johnny Mathis, Nana Mouskouri, Celine Dion, Julio Iglesias,
Frank Sinatra, Barry Manilow, Engelbert Humperdinck, and Marc Anthony.
</item 8>

<item 9>
Closer (Josh Groban album)
Closer is the second studio album by vocalist Josh Groban, released in November 2003. Much like his first studio album, half of this album's songs are sung in
English, with the remainder sung in various other languages (Italian, Spanish and French). "Closer" was the top selling classical album of the 2000s in the US,
according to Nielsen SoundScan.
</item 9>

<item 10>
Adult contemporary music
Another format, rhythmic AC, in addition to playing all the popular hot and soft AC music, past and present, places a heavy emphasis on disco as well as 1980s
and 1990s dance hits, such as those by Amber, C&C Music Factory and Black Box, and includes dance remixes of pop songs, such as the Soul Solution mix of Toni
Braxton's "Unbreak My Heart".
</item 10>
=== END ITEM id=436bbdbd2944c18a ===

=== ITEM id=23b78dfebbaf7048 ===
Gold sentences and facts:
Sentence 0: Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
  Fact 0.0: Drac's Night Out is the title of an unreleased video game.
  Fact 0.1: Drac's Night Out was developed by Mark Lesser and Rex Bradford of Microsmiths.
  Fact 0.2: Drac's Night Out was produced for the Nintendo Entertainment System.
  Fact 0.3: Drac's Night Out featured the sponsorship of the Reebok Pump shoe.
Sentence 1: During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However, competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most notable holdouts.
  Fact 1.0: During the NES era, Nintendo maintained exclusive control over titles released for the system.
  Fact 1.1: Nintendo had to approve every game released for the NES.
  Fact 1.2: Each third-party NES developer could release only up to five games per year.
  Fact 1.3: Some third parties got around the five-games-per-year limit by using different names, such as Konami's 'Ultra Games' brand.
  Fact 1.4: NES games from third parties could not be released on another console within two years.
  Fact 1.5: Nintendo was the exclusive manufacturer and supplier of NES cartridges.
  Fact 1.6: Competition from Sega's console brought an end to this practice.
  Fact 1.7: In 1991, Acclaim began releasing games for both platforms.
  Fact 1.8: Most of Nintendo's other licensees followed suit over the next several years.
  Fact 1.9: Capcom was one of the most notable holdouts; it licensed some games to Sega instead of producing them directly.
  Fact 1.10: Square was one of the most notable holdouts.
Sentence 2: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 2.0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console.
  Fact 2.1: The Nintendo Entertainment System was developed and manufactured by Nintendo.
  Fact 2.2: The NES was initially released in Japan as the Family Computer (also known as Famicom and abbreviated as FC) on July 15, 1983.
  Fact 2.3: The NES was released in North America during 1985.
  Fact 2.4: The NES was released in Europe during 1986.
  Fact 2.5: The NES was released in Australia in 1987.
  Fact 2.6: In South Korea, the NES was known as the Hyundai Comboy.
  Fact 2.7: In South Korea, the NES was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 2.8: The NES was succeeded by the Super Nintendo Entertainment System.

Retrieved items:
<item 1>
Yoshi's Story
Yoshi's Story is a side-scrolling platform game published and developed by Nintendo for the Nintendo 64. It was first released in Japan in December 1997, and
worldwide the following year. It was re-released on the Wii's Virtual Console service in 2007, and later for the Wii U's Virtual Console in 2016.
</item 1>

<item 2>
Robodemons
Robodemons is an action video game with shooting elements that was released for the Nintendo Entertainment System by Color Dreams on December 20, 1989. Like all
Color Dreams games, Robodemons was not officially licensed by Nintendo.
</item 2>

<item 3>
Dragon Knight 4
Dragon Knight 4 (ドラゴンナイト４) is an erotic role-playing video game developed by ELF Corporation and released only in Japan for several platforms between 1994 and
1997. In 1994, the game first became available for PC MS-DOS, NEC PC-9801 and X68000, with a censored version ported to the Super Nintendo Entertainment System
in 1996 and later to the PC-FX, PlayStation and Sega Saturn in 1997. It was also adapted into illustrated novels and an anime miniseries.
</item 3>

<item 4>
Drac's Night Out
Drac's Night Out is the title of an unreleased video game developed by Mark Lesser and Rex Bradford of Microsmiths that was produced for the Nintendo
Entertainment System. The game featured the sponsorship of the Reebok Pump shoe.
</item 4>

<item 5>
Nintendo Entertainment System
Nintendo was not as restrictive as Sega, which did not permit third-party publishing until Mediagenic in late summer 1988. Nintendo's intention, however, was to
reserve a large part of NES game revenue for itself. Nintendo required that they be the sole manufacturer of all cartridges, and that the publisher had to pay
in full before the cartridges for that game be produced. Cartridges could not be returned to Nintendo, so publishers assumed all the risk. As a result, some
publishers lost more money due to distress sales of remaining inventory at the end of the NES era than they ever earned in profits from sales of the games.
Because Nintendo controlled the production of all cartridges, it was able to enforce strict rules on its third-party developers, which were required to sign a
contract by Nintendo that would obligate these parties to develop exclusively for the system, order at least 10,000 cartridges, and only make five games per
year. A 1988 shortage of DRAM and ROM chips also reportedly caused Nintendo to only permit 25% of publishers' requests for cartridges. This was an average
figure, with some publishers receiving much higher amounts and others almost none.
</item 5>

<item 6>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 6>

<item 7>
Philips CD-i
Nintendo and Philips had established an agreement to co-develop a CD-ROM enhancement for the Super Nintendo Entertainment System due to licensing disagreements
with Nintendo's previous partner Sony (an agreement that produced a prototype console called the SNES-CD). While Philips and Nintendo never released such a
CD-ROM add-on, Philips was still contractually allowed to continue using Nintendo characters.
</item 7>

<item 8>
Philips CD-i
Philips at first marketed CD-i as a family entertainment product, and avoided mentioning video games to not compete against game consoles. Early software
releases focused heavily on educational, music, and self-improvement titles, with only a few games, many of them adaptations of board games such as Connect
Four. However, the system was handily beaten in the market for multimedia devices by cheap low-end PCs, and the games were the best-selling software. By 1993
Philips encouraged MS-DOS and console developers to create games, introduced a $250 peripheral with more memory and support for full-motion video, and added to
new consoles a second controller port for multiplayer games.The attempts to develop a foothold in the games market were unsuccessful, as the system was designed
strictly as a multimedia player and thus was under-powered compared to other gaming platforms on the market in most respects. Earlier CD-i games included
entries in popular Nintendo franchises, although those games were not developed by Nintendo. Specifically, a Mario game (titled Hotel Mario), and three Legend
of Zelda games were released: Zelda: The Wand of Gamelon, Link: The Faces of Evil and Zelda's Adventure.
</item 8>

<item 9>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 9>

<item 10>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 10>
=== END ITEM id=23b78dfebbaf7048 ===

=== ITEM id=05faca48d5ad2606 ===
Gold sentences and facts:
Sentence 0: In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to the celebrated performance at the 1985 Live Aid concert.
  Fact 0.0: In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name.
  Fact 0.1: Time commented with approval on Sacha Baron Cohen's singing ability.
  Fact 0.2: Time commented with approval on Sacha Baron Cohen's visual similarity to Mercury.
  Fact 0.3: In July 2013, Sacha Baron Cohen dropped out of the role due to 'creative differences' between him and the surviving band members.
  Fact 0.4: In December 2013, it was announced that Ben Whishaw had been chosen to replace Cohen in the role of Mercury.
  Fact 0.5: Ben Whishaw was best known for playing Q in the James Bond film Skyfall.
  Fact 0.6: The film is being written by Peter Morgan.
  Fact 0.7: Peter Morgan had been nominated for Oscars for his screenplays The Queen and Frost/Nixon.
  Fact 0.8: The film is being co-produced by Robert De Niro's TriBeCa Productions.
  Fact 0.9: The film will focus on Queen's formative years and the period leading up to the celebrated performance at the 1985 Live Aid concert.
Sentence 1: The Godfather Part II is a 1974 American crime film produced and directed by Francis Ford Coppola from a screenplay co-written with Mario Puzo, starring Al Pacino and Robert De Niro. Partially based on Puzo's 1969 novel The Godfather, the film is both sequel and prequel to The Godfather, presenting parallel dramas: one picks up the 1958 story of Michael Corleone (Pacino), the new Don of the Corleone crime family, protecting the family business in the aftermath of an attempt on his life; the prequel covers the journey of his father, Vito Corleone (De Niro), from his Sicilian childhood to the founding of his family enterprise in New York City.
  Fact 1.0: The Godfather Part II is a 1974 American crime film produced and directed by Francis Ford Coppola.
  Fact 1.1: The Godfather Part II was written from a screenplay co-written by Francis Ford Coppola and Mario Puzo.
  Fact 1.2: The Godfather Part II stars Al Pacino and Robert De Niro.
  Fact 1.3: The Godfather Part II is partially based on Puzo's 1969 novel The Godfather.
  Fact 1.4: The Godfather Part II is both a sequel and a prequel to The Godfather.
  Fact 1.5: One storyline of The Godfather Part II picks up the 1958 story of Michael Corleone (Pacino), the new Don of the Corleone crime family.
  Fact 1.6: Michael Corleone is protecting the family business in the aftermath of an attempt on his life.
  Fact 1.7: The prequel storyline covers the journey of Michael Corleone's father, Vito Corleone (De Niro).
  Fact 1.8: The prequel storyline covers Vito Corleone's journey from his Sicilian childhood to the founding of his family enterprise in New York City.

Retrieved items:
<item 1>
John Cazale
John Holland Cazale (/ kəˈzeɪl /; Italian pronunciation: (kaˈdzaːle); August 12, 1935 -- March 13, 1978) was an American actor. He appeared in five films over a
period of six years, all of which were nominated for the Academy Award for Best Picture: The Godfather, The Conversation, The Godfather Part II, Dog Day
Afternoon, and The Deer Hunter. He appeared in archival footage in The Godfather Part III, also nominated for Best Picture, making him the only actor to have
this multi-film distinction. From his start as a theater actor, he became one of Hollywood's premier character actors, starting with his role as the doomed,
weak - minded Fredo Corleone opposite longtime friend Al Pacino in Francis Ford Coppola's film The Godfather and its 1974 sequel. Cazale chose to continue
acting despite being diagnosed with lung cancer. He died in New York City on March 13, 1978, shortly after completing his role in The Deer Hunter.
</item 1>

<item 2>
Tom Hagen
Thomas ``Tom ''Hagen is a fictional character in Mario Puzo's novel Godfather and Francis Ford Coppola's films The Godfather and The Godfather Part II. He is
portrayed by Robert Duvall in the films.
</item 2>

<item 3>
Nino Rota
Giovanni ``Nino ''Rota (3 December 1911 -- 10 April 1979) was an Italian composer, pianist, conductor and academic who is best known for his film scores,
notably for the films of Federico Fellini and Luchino Visconti. He also composed the music for two of Franco Zeffirelli's Shakespeare films, and for the first
two films of Francis Ford Coppola's Godfather trilogy, receiving the Academy Award for Best Original Score for The Godfather Part II (1974).
</item 3>

<item 4>
Vito Corleone
Vito Andolini Corleone is a fictional character in Mario Puzo's novel "The Godfather" and in the first two of Francis Ford Coppola's film trilogy. He is
portrayed by Marlon Brando in "The Godfather" and then, as a young man, by Robert De Niro in "The Godfather Part II". He is an orphaned Sicilian immigrant who
builds a Mafia empire. Upon his death, Michael, his youngest son, succeeds him as the don of the Corleone crime family.
</item 4>

<item 5>
Al Neri
Albert ``Al ''Neri is a fictional character appearing in Mario Puzo's novel The Godfather and Francis Ford Coppola's trilogy of films based on it. In all three
motion pictures, he is portrayed by actor Richard Bright. He functions as Michael Corleone's personal enforcer and assassin.
</item 5>

<item 6>
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 6>

<item 7>
Al Viola
Alfred Viola (June 16, 1919 – February 21, 2007) was an American jazz guitarist who worked with Frank Sinatra for 25 years and also played the mandolin on the
soundtrack of the film "The Godfather."
</item 7>

<item 8>
Lenny Montana
Lenny Montana (born Leonardo Passafaro; March 13, 1926 -- May 12, 1992) was an American actor who played the role of feared hitman Luca Brasi in The Godfather.
Prior to becoming an actor, he had a successful career as a professional wrestler as well as an enforcer for the Colombo family.
</item 8>

<item 9>
Il figlioccio del padrino
Il figlioccio del padrino ("The Godson of the Godfather") is a 1973 Italian comedy film directed by Mariano Laurenti. A parody of "The Godfather", it was mainly
shot in Acireale. The film got a good commercial success, grossing about 500 million lire.
</item 9>

<item 10>
The Godfather Part II
The Godfather Part II is a 1974 American crime film produced and directed by Francis Ford Coppola from a screenplay co-written with Mario Puzo, starring Al
Pacino and Robert De Niro. Partially based on Puzo's 1969 novel The Godfather, the film is both sequel and prequel to The Godfather, presenting parallel dramas:
one picks up the 1958 story of Michael Corleone (Pacino), the new Don of the Corleone crime family, protecting the family business in the aftermath of an
attempt on his life; the prequel covers the journey of his father, Vito Corleone (De Niro), from his Sicilian childhood to the founding of his family enterprise
in New York City.
</item 10>
=== END ITEM id=05faca48d5ad2606 ===

=== ITEM id=666a5a5284bf15f5 ===
Gold sentences and facts:
Sentence 0: John Knox (1505–1572), a Scot who had spent time studying under Calvin in Geneva, returned to Scotland and urged his countrymen to reform the Church in line with Calvinist doctrines. After a period of religious convulsion and political conflict culminating in a victory for the Protestant party at the Siege of Leith the authority of the Church of Rome was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560. The Church was eventually organised by Andrew Melville along Presbyterian lines to become the national Church of Scotland. King James VI and I moved the Church of Scotland towards an episcopal form of government, and in 1637, James' successor, Charles I and William Laud, the Archbishop of Canterbury, attempted to force the Church of Scotland to use the Book of Common Prayer. What resulted was an armed insurrection, with many Scots signing the Solemn League and Covenant. The Covenanters would serve as the government of Scotland for nearly a decade, and would also send military support to the Parliamentarians during the English Civil War. Following the restoration of the monarchy in 1660, Charles II, despite the initial support that he received from the Covenanters, reinstated an episcopal form of government on the church.
  Fact 0.0: John Knox (1505–1572) was a Scot.
  Fact 0.1: John Knox had spent time studying under Calvin in Geneva.
  Fact 0.2: John Knox returned to Scotland.
  Fact 0.3: John Knox urged his countrymen to reform the Church in line with Calvinist doctrines.
  Fact 0.4: A period of religious convulsion and political conflict in Scotland culminated in a victory for the Protestant party at the Siege of Leith.
  Fact 0.5: The authority of the Church of Rome in Scotland was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560.
  Fact 0.6: The Church of Scotland was eventually organised by Andrew Melville along Presbyterian lines.
  Fact 0.7: The Church of Scotland was organised to become the national Church of Scotland.
  Fact 0.8: King James VI and I moved the Church of Scotland towards an episcopal form of government.
  Fact 0.9: Charles I was the successor of King James VI and I.
  Fact 0.10: In 1637, Charles I and William Laud attempted to force the Church of Scotland to use the Book of Common Prayer.
  Fact 0.11: William Laud was the Archbishop of Canterbury.
  Fact 0.12: The 1637 attempt resulted in an armed insurrection, with many Scots signing the Solemn League and Covenant.
  Fact 0.13: The Covenanters would serve as the government of Scotland for nearly a decade.
  Fact 0.14: The Covenanters would send military support to the Parliamentarians during the English Civil War.
  Fact 0.15: Following the restoration of the monarchy in 1660, Charles II reinstated an episcopal form of government on the church.
  Fact 0.16: Charles II had received initial support from the Covenanters.
Sentence 1: The First Blast of the Trumpet Against the Monstruous Regiment of Women is a polemical work by the Scottish reformer John Knox, published in 1558. It attacks female monarchs, arguing that rule by females is contrary to the Bible.
  Fact 1.0: The First Blast of the Trumpet Against the Monstruous Regiment of Women is a polemical work by the Scottish reformer John Knox.
  Fact 1.1: The First Blast of the Trumpet Against the Monstruous Regiment of Women was published in 1558.
  Fact 1.2: The First Blast of the Trumpet Against the Monstruous Regiment of Women attacks female monarchs.
  Fact 1.3: The First Blast of the Trumpet Against the Monstruous Regiment of Women argues that rule by females is contrary to the Bible.

Retrieved items:
<item 1>
The First Blast of the Trumpet Against the Monstruous Regiment of Women
The First Blast of the Trumpet Against the Monstruous Regiment of Women is a polemical work by the Scottish reformer John Knox, published in 1558. It attacks
female monarchs, arguing that rule by females is contrary to the Bible.
</item 1>

<item 2>
Age of Enlightenment
Francesco Algarotti, writing for a growing female audience, published Il Newtonianism per le dame, which was a tremendously popular work and was translated from
Italian into English by Elizabeth Carter. A similar introduction to Newtonianism for women was produced by Henry Pembarton. His A View of Sir Isaac Newton's
Philosophy was published by subscription. Extant records of subscribers show that women from a wide range of social standings purchased the book, indicating the
growing number of scientifically inclined female readers among the middling class. During the Enlightenment, women also began producing popular scientific works
themselves. Sarah Trimmer wrote a successful natural history textbook for children titled The Easy Introduction to the Knowledge of Nature (1782), which was
published for many years after in eleven editions.
</item 2>

<item 3>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 3>

<item 4>
Diana E. H. Russell
Diana E. H. Russell (born 6 November 1938) is a feminist writer and activist. Born and raised in Cape Town, South Africa, she moved to England in 1957, and then
to the United States in 1961. For the past 45 years she has been engaged in research on sexual violence against women and girls. She has written numerous books
and articles on rape, including marital rape, femicide, incest, misogynist murders of women, and pornography. For "The Secret Trauma", she was co-recipient of
the 1986 C. Wright Mills Award. She was also the recipient of the 2001 Humanist Heroine Award from the American Humanist Association. She was also an organizer
of the First International Tribunal on Crimes against Women, in Brussels in March 1976.
</item 4>

<item 5>
Presbyterianism
John Knox (1505–1572), a Scot who had spent time studying under Calvin in Geneva, returned to Scotland and urged his countrymen to reform the Church in line
with Calvinist doctrines. After a period of religious convulsion and political conflict culminating in a victory for the Protestant party at the Siege of Leith
the authority of the Church of Rome was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560. The Church was
eventually organised by Andrew Melville along Presbyterian lines to become the national Church of Scotland. King James VI and I moved the Church of Scotland
towards an episcopal form of government, and in 1637, James' successor, Charles I and William Laud, the Archbishop of Canterbury, attempted to force the Church
of Scotland to use the Book of Common Prayer. What resulted was an armed insurrection, with many Scots signing the Solemn League and Covenant. The Covenanters
would serve as the government of Scotland for nearly a decade, and would also send military support to the Parliamentarians during the English Civil War.
</item 5>

<item 6>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 6>

<item 7>
Presbyterianism
Presbyterian history is part of the history of Christianity, but the beginning of Presbyterianism as a distinct movement occurred during the 16th - century
Protestant Reformation. As the Catholic Church resisted the reformers, several different theological movements splintered from the Church and bore different
denominations. Presbyterianism was especially influenced by the French theologian John Calvin, who is credited with the development of Reformed theology, and
the work of John Knox, a Scotsman and a Roman Catholic Priest, who studied with Calvin in Geneva, Switzerland. He brought back Reformed teachings to Scotland.
The Presbyterian church traces its ancestry back primarily to England and Scotland. In August 1560 the Parliament of Scotland adopted the Scots Confession as
the creed of the Scottish Kingdom. In December 1560, the First Book of Discipline was published, outlining important doctrinal issues but also establishing
regulations for church government, including the creation of ten ecclesiastical districts with appointed superintendents which later became known as
presbyteries.
</item 7>

<item 8>
Knox United Church (Saskatoon)
Knox United Church is a designated municipal heritage building at 838 Spadina Crescent East, in the Central Business District, of Saskatoon, Saskatchewan,
Canada.
</item 8>

<item 9>
Lord Borthwick
Alexander Nisbet relates that "the first of this ancient and noble family came from Hungary to Scotland, in the retinue of Queen Margaret, in the reign of
Malcolm Canmore, "anno Domini" 1057. A Thomas de Borthwick is mentioned in a charter of Sir Robert Lauder of Quarrelwood, in the reign of King Alexander II."
</item 9>

<item 10>
Presbyterianism
Presbyterian denominations that trace their heritage to the British Isles usually organise their church services inspired by the principles in the Directory of
Public Worship, developed by the Westminster Assembly in the 1640s. This directory documented Reformed worship practices and theology adopted and developed over
the preceding century by British Puritans, initially guided by John Calvin and John Knox. It was enacted as law by the Scottish Parliament, and became one of
the foundational documents of Presbyterian church legislation elsewhere.
</item 10>
=== END ITEM id=666a5a5284bf15f5 ===
