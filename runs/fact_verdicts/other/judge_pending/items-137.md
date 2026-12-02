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

=== ITEM id=e45a8f76d721bb62 ===
Gold sentences and facts:
Sentence 0: John André (2 May 1750 – 2 October 1780) was a British Army officer hanged as a spy by the Continental Army during the American Revolutionary War for assisting Benedict Arnold's attempted surrender of the fort at West Point, New York to the British.
  Fact 0.0: John André lived from 2 May 1750 to 2 October 1780.
  Fact 0.1: John André was a British Army officer.
  Fact 0.2: John André was hanged as a spy by the Continental Army during the American Revolutionary War.
  Fact 0.3: John André was hanged for assisting Benedict Arnold's attempted surrender of the fort at West Point, New York, to the British.
Sentence 1: Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American Continental Army, and later defected to the British Army.
  Fact 1.0: Benedict Arnold lived from January 14, 1741 (Old Style: January 3, 1740) to June 14, 1801.
  Fact 1.1: Benedict Arnold was a general during the American Revolutionary War.
  Fact 1.2: Benedict Arnold fought for the American Continental Army.
  Fact 1.3: Benedict Arnold later defected to the British Army.

Retrieved items:
<item 1>
Kenneth Anderson (British Army officer)
General Sir Kenneth Arthur Noel Anderson, (25 December 1891 – 29 April 1959) was a senior British Army officer who saw service in both World wars.

 He is mainly remembered as the commander of the British First Army during Operation Torch, the Allied invasion of North Africa.

 He had an outwardly reserved character and did not court popularity either with his superiors or with the public.

 His American superior, General Dwight D. Eisenhower, wrote that he was "blunt, at times to the point of rudeness".

 In consequence he is less well known than many of his contemporaries.

 Richard Mead wrote that "He handled a difficult campaign more competently than his critics suggest, but competence without flair was not good enough for a top
commander in 1944".
</item 1>

<item 2>
Battle of Blue Licks
The Battle of Blue Licks, fought on August 19, 1782, was one of the last battles of the American Revolutionary War.

 The battle occurred ten months after Lord Cornwallis's famous surrender at Yorktown, which had effectively ended the war in the east.

 On a hill next to the Licking River in what is now Robertson County, Kentucky (but was then in Kentucky County, Virginia), a force of about 50 American and
Canadian Loyalists along with 300 American Indians ambushed and routed 182 Kentucky militiamen.

 It was the last victory for the Loyalists and Natives during the frontier war.
</item 2>

<item 3>
List of Continental Army units
The Continental Army was the national army of first the Thirteen Colonies, and then the independent United States, during the American Revolutionary War,
established by a resolution of the Congress on June 14, 1775, three days before the Battle of Bunker Hill, where it saw its first action under that title.

.

 The Continental Congress took a number of steps in the spring of 1775 to create the army in response to the Battles of Lexington and Concord in April and the
seizure of Fort Ticonderoga in May.

 The units composing the Continental Army changed frequently, especially in the first two years of the war.

 From 1777 to the close of the war, the organization of the Continental Army became progressively more systematic and sophisticated.

 The Continental Army that served at Yorktown in 1781 bore very little resemblance to the Continental Army that blockaded Boston in 1775.
</item 3>

<item 4>
William Farrar Smith
William Farrar Smith (February 17, 1824 – February 28, 1903), known as ‘Baldy’ Smith, was a Union general in the American Civil War, notable for attracting the
extremes of glory and blame.

 He was praised for his gallantry in the Seven Days Battles and the Battle of Antietam, but was demoted for insubordination after the disastrous defeat at the
Battle of Fredericksburg.

 As chief engineer of the Army of the Cumberland, he achieved recognition by restoring a supply line that saved that army from starvation and surrender, known
the “Cracker Line”, that helped Union troops to success in the Chattanooga Campaign in the autumn of 1863.

 Leading the first operation against Petersburg, Smith’s hesitation, possibly illness-related, cost the Union a prime opportunity for a quick end to the war,
and he was relieved of command.
</item 4>

<item 5>
John F. Anderson
John Francis Anderson was an officer in the Union Army during the American Civil War.

 When the war broke out, Anderson who was the son of Maine's former Governor Hugh J. Anderson was initially commissioned First Lieutenant in the militia; and on
September 2, 1861, Anderson became the adjutant of the 24th Regiment Massachusetts Volunteer Infantry.

 He was appointed to Maj. Gen. John G. Foster's staff as a major and an aide-de-camp on June 9, 1863 and served with that officer for most of the remainder of
the war, resigning on March 27, 1865.

 On December 11, 1866, President Andrew Johnson nominated Major Anderson to the honorary grade of brevet brigadier general, to rank from March 13, 1865 and the
United States Senate confirmed the award on February 6, 1867.
</item 5>

<item 6>
Lewis Nicola
Lewis Nicola (1717 – August 9, 1807) was an Irish-born American military officer, merchant, and writer who held various military and civilian positions
throughout his career.

 Nicola is most notable for authoring the Newburgh letter, which urged George Washington to assume a royal title.

 Born in Dublin, Ireland, Nicola had been an officer in the British Army, serving in Europe before immigrating to the Thirteen Colonies.

 Establishing a residence in Philadelphia with his family, Nicola opened a library in 1767 and was active in colonial philosophical organizations.

 As a result of his work to establish the American Philosophical Society, he was elected as one of its curators.

 When the American Revolution broke out, Nicola offered his services to the colonial government, which eventually appointed him to various positions with local
forces.
</item 6>

<item 7>
Westervelt massacre
The Westervelt massacre, also known as the Westerfield massacre, was an indigenous attack on a caravan of Dutch frontier settlers that occurred during the
American Revolutionary War around 3:00 am on June 27, 1780 in Kentucky County, Virginia, the present day state of Kentucky.

 It remains one of the largest massacres in Kentucky state history.

 The settlers were traveling southeast from Low Dutch Station to Harrod's Town.

 The settler relocation was in part a reaction to British Captain Henry Bird's invasion of Kentucky.

 The area immediately east of Low Dutch Station had been overrun with British allied Indians.

 Harrod's Town was fortified and a move south would lead the settlers away from Captain Bird's invading army from the north.

 The caravan was ambushed in a surprise attack, during the night, after a day's travel of twelve miles.

 The exact location of the massacre is not definitively known.

 However, it is likely to have occurred at Floyd's Fork and Broad Run.

 The caravan was formed by Jacobus Westervelt and consisted of forty-one settlers from ten different families.

 Ten of the seventeen settlers killed were members of the Westervelt family.
</item 7>

<item 8>
1st Virginia State Regiment
The 1st Virginia State Regiment was a regiment of Virginia Militia that fought during the American Revolutionary War.

 The regiment was authorized by the General Assembly of the Commonwealth of Virginia in December 1776 as a force of regular troops for the Commonwealth's
defense.

 In 1777, Virginia had difficulty meeting its quota for the regular line of the Continental Army.

 As a result, in July 1777 under the command of Colonel George Gibson, the regiment began a march North to temporarily join the Continental Army in the
Philadelphia Campaign.

 In January 1778, the Virginia General Assembly passed an act directing that the 1st Virginia State Regiment "now in Continental service, be continued in said
service instead of the Ninth Virginia Regiment, made prisoners by the enemy in the Battle of Germantown."

 The regiment camped at Valley Forge in the winter of 1777-78 and at Middlebrook in the winter of 1778-79 and participated in the Battle of Monmouth.

 The regiment remained in the service of the Continental Army until late 1779 when redeployed Virginia.
</item 8>

<item 9>
Operation Barras
Operation Barras was a British Army operation that took place in Sierra Leone on 10 September 2000, during the late stages of that nation's civil war.

 The operation aimed to release five British soldiers of the Royal Irish Regiment who had been held by a militia group known as the "West Side Boys".

 The soldiers were part of a patrol that was returning from a visit to Jordanian peacekeepers attached to the United Nations Mission in Sierra Leone (UNAMSIL)
at Masiaka on 25 August 2000 when they turned off the main road and down a track towards the village of Magbeni.

 There the patrol was overwhelmed by a large number of heavily armed rebels, taken prisoner, and transported to Gberi Bana on the opposite side of Rokel Creek.
</item 9>

<item 10>
Battle of Piqua
The Battle of Piqua, also known as the Battle of Pekowee or Pekowi, was part of the western campaign during the American Revolutionary War.

 Led by General George Rogers Clark, over 1,000 soldiers (among them Daniel Boone and Simon Kenton) crossed the Ohio River near present-day Cincinnati and
burned five Shawnee villages, including Old Chillicothe, along the Little Miami River.

 Peter Loramie's Store, a British trading post-located in what was later Fort Loramie, Ohio in Shelby County, Ohio-, was also burned by Clark's men.

 The Shawnee gradually withdrew during the first few days before finally engaging American forces 7 miles west of Springfield, Ohio on August 8, 1780.

 Joseph Rogers, a cousin of George Rogers Clark, had previously accompanied him to Kentucky and was later captured by the Shawnee near Maysville.

 Despite having been adopted by the tribe, he was killed during the battle while trying to join American forces.
</item 10>

<item 11>
Pulaski's Legion
Pulaski's Legion was raised on March 28, 1778 at Baltimore, Maryland under the command of Kazimierz Pułaski for service with the Continental Army during the
American Revolutionary War.

 The Legion consisted of one troop of lancers, two troops of dragoons and 200 light infantry soldiers.

 It was one of the few cavalry regiments in the American Continental Army.
</item 11>

<item 12>
Benjamin Lincoln
Benjamin Lincoln (January 24, 1733 (O.S. January 13, 1732) – May 9, 1810) was an American army officer.

 He served as a major general in the Continental Army during the American Revolutionary War.

 Lincoln is notable for being involved in three major surrenders during the war: his participation in the Battles of Saratoga (sustaining a wound shortly
afterward) contributed to John Burgoyne's surrender of a British army, he oversaw the largest American surrender of the war at the 1780 Siege of Charleston,
and, as George Washington's second in command, he formally accepted the British surrender at Yorktown.
</item 12>

<item 13>
Benjamin Logan
Benjamin Logan (c.1742 – December 11, 1802) was an American pioneer, soldier, and politician from Shelby County, Kentucky.

 As colonel of the Kentucky County, Virginia militia during the American Revolutionary War, he was second-in-command of all the militia in Kentucky.

 He was also a leader in Kentucky's efforts to become a state.

 His brother, John Logan, was the first state treasurer of Kentucky.
</item 13>

<item 14>
Siege of Yorktown
The Siege of Yorktown, also known as the Battle of Yorktown, the Surrender at Yorktown, German Battle or the Siege of Little York, ending on October 19, 1781,
at Yorktown, Virginia, was a decisive victory by a combined force of American Continental Army troops led by General George Washington and French Army troops
led by the Comte de Rochambeau over a British Army commanded by British peer and Lieutenant General Charles Cornwallis.

 The culmination of the Yorktown campaign, the siege proved to be the last major land battle of the American Revolutionary War in the North American theater, as
the surrender by Cornwallis, and the capture of both him and his army, prompted the British government to negotiate an end to the conflict.

 The battle boosted faltering American morale and revived French enthusiasm for the war, as well as undermining popular support for the conflict in Great
Britain.
</item 14>

<item 15>
Battle of Germantown
The Battle of Germantown was a major engagement in the Philadelphia campaign of the American Revolutionary War.

 It was fought on October 4, 1777, at Germantown, Pennsylvania, between the British Army led by Sir William Howe, and the American Continental Army, with the
2nd Canadian Regiment, under George Washington.
</item 15>

<item 16>
John André
John André (2 May 1750 – 2 October 1780) was a British Army officer hanged as a spy by the Continental Army during the American Revolutionary War for assisting
Benedict Arnold's attempted surrender of the fort at West Point, New York to the British.
</item 16>

<item 17>
John Logan (pioneer)
John Logan (1747July 1807) was a pioneer and politician from the U.S. state of Virginia and later, Kentucky.

 He participated in Lord Dunmore's War in 1774, serving under his brother, Benjamin.

 After moving to Kentucky County, Virginia, he took part in several expeditions against the Shawnee, including some led by Daniel Boone, John Bowman, and George
Rogers Clark.

 After Kentucky County was split into three counties, Logan represented his home county, Lincoln in the Virginia House of Delegates and at several of the
conventions that effected the separation of Virginia from Kentucky.
</item 17>

<item 18>
Board of War
The Board of War, also known as the Board of War and Ordnance, was created by the Second Continental Congress as a special standing committee to oversee the
American Continental Army's administration and to make recommendations regarding the army to Congress.

 On January 24, 1776, Congressional delegate Edward Rutledge, echoing Gen. George Washington's own concerns, suggested that a war office similar to Britain's be
established.

 Pressure from Washington and the large volume of military business led Congress to establish the Board of War and Ordnance on June 12, 1776.

 Five delegates of Congress, initially John Adams, Roger Sherman, Benjamin Harrison, James Wilson, and Edward Rutledge, assisted by a permanent secretary,
Richard Peters, composed the Board of War.

 They assumed the prescribed responsibilities for compiling a master roster of all Continental Army officers; monitoring returns of all troops, arms, and
equipment; maintaining correspondence files; and securing prisoners of war.

 The Board of War began functioning on June 21, 1776.
</item 18>

<item 19>
National Memorial Arch
The United States National Memorial Arch, located in Valley Forge National Historical Park, Chester County, Pennsylvania, is a monument built to celebrate the
arrival of General George Washington and the Continental Army at Valley Forge.

 Valley Forge was the military camp 18 miles northwest of Philadelphia where the American Continental Army spent the winter of 1777–78 during the American
Revolutionary War.

 Starvation, disease, malnutrition, and exposure killed more than 2,500 American soldiers by the end of February 1778.
</item 19>

<item 20>
Benedict Arnold
Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American
Continental Army, and later defected to the British Army.

 While a general on the American side, he obtained command of the fortifications at West Point, New York (which after 1802 would become the site of the U.S.
Military Academy), overlooking the cliffs at the Hudson River (upriver from British-occupied New York City), and planned to surrender them to British forces.

 This plan was exposed in September 1780.

 He was commissioned into the British Army as a brigadier general.
</item 20>
=== END ITEM id=e45a8f76d721bb62 ===

=== ITEM id=9f792efe503ef195 ===
Gold sentences and facts:
Sentence 0: The Pan-American Highway is a network of roads measuring about 30,000 kilometres ( 19,000 mi ) in total length . Except for a rainforest break of approximately 160 km ( 100 mi ) , called the Darién Gap , the road links almost all of the Pacific coastal countries of the Americas in a connected highway system . According to Guinness World Records , the Pan-American Highway is the world 's longest `` motorable road '' . However , because of the Darién Gap , it is not possible to cross between South America and Central America with conventional highway vehicles . Without an all - terrain vehicle , it is necessary to circumnavigate this terrestrial stretch by sea .
  Fact 0.0: The Pan-American Highway is a network of roads.
  Fact 0.1: The Pan-American Highway measures about 30,000 kilometres (19,000 mi) in total length.
  Fact 0.2: The Pan-American Highway has a rainforest break of approximately 160 km (100 mi).
  Fact 0.3: The rainforest break of the Pan-American Highway is called the Darién Gap.
  Fact 0.4: Apart from the Darién Gap, the Pan-American Highway links almost all of the Pacific coastal countries of the Americas.
  Fact 0.5: The Pan-American Highway links those countries in a connected highway system.
  Fact 0.6: According to Guinness World Records, the Pan-American Highway is the world's longest 'motorable road'.
  Fact 0.7: Because of the Darién Gap, it is not possible to cross between South America and Central America with conventional highway vehicles.
  Fact 0.8: Without an all-terrain vehicle, it is necessary to go around the terrestrial stretch of the Darién Gap by sea.

Retrieved items:
<item 1>
Pan-American Highway
British Columbia Highway 99 provides an alternate route from Highway 97 just north of Cache Creek that runs through Whistler and Vancouver before ending at the
Canada -- US border at the north end of Interstate 5 in Washington State , the beginning of the official Pan-American route south of British Columbia .
Meanwhile , Alberta Highway 2 runs south and east to Alberta Highway 3 leading into Lethbridge , then south on Alberta Highway 4 to the Canada -- US border
where it becomes Interstate 15 in Montana , the first official stretch of the Pan-American Highway south of the Alberta route . I - 15 runs south all the way to
San Diego where it converges with Interstate 5 then heads east as Interstate 8 . This links indirectly via a short stretch of Interstate 10 to Interstate 19
that becomes a spur of the Pan-American highway through Mexico at the Nogales border crossing . In 1966 , the Federal Highway Administration designated the
entire Interstate Highway System part of the Pan-American Highway System . However comprehensive this designation , there are certain interstates and other
smaller highways that attract particular attention because of special names that have been officially or unofficially attached or identity claims that have been
made .
</item 1>

<item 2>
Pan-American Highway
The official route of the Pan-American Highway through Mexico ( where it is known as the Inter-American Highway ) starts at Nuevo Laredo , Tamaulipas ( opposite
Laredo , Texas ) and goes south to Mexico City along Mexican Federal Highway 85 . Later branches were built to the border as follows : Nogales spur -- Mexican
Federal Highway 15 from Mexico City El Paso spur -- Mexican Federal Highway 45 from Highway 85 north of Mexico City to Ciudad Juárez , Chihuahua ) Eagle Pass
spur -- unknown , possibly Mexican Federal Highway 57 from Mexico City to Piedras Negras , Coahuila Pharr spur -- Mexican Federal Highway 40 from Monterrey to
Reynosa , Tamaulipas Brownsville spur -- Mexican Federal Highway 101 from Ciudad Victoria to Matamoros , Tamaulipas From Mexico City to the border with
Guatemala , the highway follows Mexican Federal Highway 190 . Central America ( edit ) Pan-American Highway in Chimaltenango ( Guatemala ) , 2001 .
</item 2>

<item 3>
Pan-American Highway
The Independent ( UK ) . Retrieved 3 August 2010 . Sources ( edit ) Plan Federal Highway System , New York Times May 15 , 1932 page XX7 Reported from the Motor
World , New York Times January 26 , 1936 page XX6 Hemisphere Road is Nearer Reality , New York Times January 7 , 1953 page 58 1997 -- 98 AAA Caribbean , Central
America and South America map Popular Mechanics , March 1943 , Longest Road In The World External links ( edit ) Media related to Pan-American Highway at
Wikimedia Commons Pan-American Highway travel guide from Wikivoyage Geographic data related to Pan-American Highway at OpenStreetMap Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Pan-American_Highway&oldid=838034809 '' Categories : Pan-American Highway Hidden categories : Articles containing
French - language text Articles containing Portuguese - language text Articles containing Spanish - language text Webarchive template wayback links CS1 Spanish
- language sources ( es ) All articles with dead external links Articles with dead external links from March 2018 Articles with permanently dead external links
Pages using div col with deprecated parameters All articles with unsourced statements Articles with
</item 3>

<item 4>
Pan-American Highway
In Canada , Ontario Highway 402 and other freeways in the Windsor - Quebec City Corridor can be considered a northeastward extension of this version the NAFTA
superhighway . To the southwest , from western Kentucky to the Mexican border , there is currently no single superhighway yet completed . Pending completion of
I - 69 , the main highway links to Mexico follow parts of US routes 45 and 51 from Kentucky to western Tennessee , I - 155 into Missouri , parts of Interstates
55 and 40 from Missouri to Arkansas , and I - 30 to the Texas stretch of I - 35 that continues to the Mexican border at Laredo , Texas . The incompleted section
of I - 69 south of Kentucky is expected to eventually continue southwestward to the Texas Gulf Coast . It will have a spur linking to the original Pan-American
route through Mexico to Laredo , and additional branches extending to the Mexican spurs that cross the border at Pharr , Texas , and Brownsville , Texas .
Mexico ( edit ) 1933 map of the Inter-American Highway portion of the Pan-American Highway .
</item 4>

<item 5>
Pan-American Highway
Travelers would then be able to ferry from Key West to Havana , drive to the eastern tip of Cuba , ferry to Haiti , drive through Haiti and the Dominican
Republic , and ferry again to Puerto Rico . Included in this system would also be a ferry from the western tip of Cuba to the Yucatán Peninsula . Mexico has
already surveyed a route which will run across the Yucatán , Campeche , and Chiapas to San Cristobal de Las Casas , on the Pan American Highway . ( `` The Pan
American Highway System '' by Travel Division Pan American Union , Washington D.C. October 1947 ) Art and culture ( edit ) Travel writer Tim Cahill wrote a book
, Road Fever , about his record - setting 24 - day drive from Ushuaia in the Argentine province of Tierra del Fuego to Prudhoe Bay in the U.S. state of Alaska
with professional long - distance driver Garry Sowerby , much of their route following the Pan-American Highway . In the British motoring show Top Gear , the
presenters drove on a section of the road in their off - road vehicles in the Bolivian Special .
</item 5>

<item 6>
Pan-American Highway
Pan-American Highway - wikipedia Pan-American Highway Jump to : navigation , search `` Panamericana '' redirects here . For the film , see Panamericana ( film )
. Not to be confused with CANAMEX Corridor . The Pan-American Highway from Prudhoe Bay , U.S.A. to Quellón , Chile and Ushuaia , Argentina , with official and
unofficial routes shown in South America , and a few selected unofficial routes shown through the United States and Canada as they existed in the early 1960 's
. In 1966 the new U.S. Interstate highway system brought official status to most previously unofficial routes in the lower 48 states . The Pan-American Highway
is a network of roads measuring about 30,000 kilometres ( 19,000 mi ) in total length . Except for a rainforest break of approximately 160 km ( 100 mi ) ,
called the Darién Gap , the road links almost all of the Pacific coastal countries of the Americas in a connected highway system . According to Guinness World
Records , the Pan-American Highway is the world 's longest `` motorable road '' .
</item 6>

<item 7>
Pan-American Highway
Several southern highway termini are claimed to exist , including the cities of Puerto Montt and Quellón in Chile and Ushuaia in Argentina . West and north of
the Darien Gap , it is also known as the Inter-American Highway through Central America and Mexico where it splits into several spurs leading to the Mexico --
US border . The entire Interstate Highway System in the United States has been officially designated part of the Pan American system by the Federal Highway
Administration , although this has never been reflected in any of the official interstate signage . Of the many freeways that make up this very comprehensive
system , there are several that stand out because of their mainly north - south orientation and their links to the main Mexican route and its spurs . These
include the following : Interstate 8 indirectly connects Interstate 19 and its Mexican spur at Nogales with I - 5 and Interstate 15 at San Diego , each of which
leads on separate routes from the latter city towards the Alaska Highway . The north end of I - 5 links indirectly with British Columbia Highway 97 north of the
Canada -- US border . BC 97 becomes the Alaska Highway at Dawson Creek .
</item 7>

<item 8>
Pan-American Highway
However , because of the Darién Gap , it is not possible to cross between South America and Central America with conventional highway vehicles . Without an all
- terrain vehicle , it is necessary to circumnavigate this terrestrial stretch by sea . The Pan-American Highway passes through many diverse climates and
ecological types , from dense jungles , to arid deserts , some of which are passable only during the dry season , and in many regions driving is occasionally
hazardous .
</item 8>

<item 9>
Pan-American Highway
Pan-American Highway at David , Chiriquí The Pan-American ( or Inter-American ) highway passes through the Central American countries with the highway
designation of CA - 1 ( Central American Highway 1 ) . In Guatemala , it passes through 10 departments , including The Department Of Guatemala , where it passes
through Guatemala City . In El Salvador , it passes through the cities of Santa Ana , Santa Tecla , Antiguo Cuscatlán , San Salvador , San Martín , San Miguel ,
and crosses the border into Honduras at Amatillo . From Honduras , it passes into Nicaragua , passing though the Nicaraguan cities of Chinandega , Estelí ,
Sebaco Matagalpa , León , and Managua , before entering Costa Rica at Peñas Blancas . In Costa Rica , it passes through Liberia , San José , Cartago , Pérez
Zeledón , Palmares , Neily , before crossing into Panama at Paso Canoas . In Panama , it crosses the Panama Canal via the Centennial Bridge , and ends at Yaviza
, at the edge of the Darién Gap .
</item 9>

<item 10>
Pan-American Highway
2011 . p. 5 . Archived from the original ( PDF ) on 2012 - 05 - 14 . Retrieved 2012 - 01 - 26 . Jump up ^ `` ' Super corridor ' theories simply updated old idea
'' . The Star Phoenix . August 28 , 2007 . Archived from the original on March 1 , 2015 . Retrieved 2008 - 04 - 15 . Jump up ^ `` Federal Definition '' .
Canamex coalition . Archived from the original on 2008 - 01 - 10 . Jump up ^ `` Datos Viales de Puebla '' ( PDF ) ( in Spanish ) . Dirección General de
Servicios Técnicos , Secretaría de Comunicaciones y Transportes. 2011 . pp. 2 -- 3 . Archived from the original ( PDF ) on 2012 - 05 - 14 . Retrieved 2012 - 03
- 29 .
</item 10>

<item 11>
Pan-American Highway
The Pan American Highway Association claims U.S. Route 81 from its main point of separation from I - 35 south of McPherson , Kansas , to Watertown , South
Dakota , where it merges with I - 29 running north to the Canada -- US border near Winnipeg . There it links with the Thunder Bay - Alberta section of the Trans
- Canada . Unlike the interstate highways through San Antonio and Albuquerque , the claim for Highway 81 remains unofficial . Beyond Alberta , the Alaska
Highway through Alaska , Yukon and British Columbia is also claimed as a de facto part of the Pan-American Highway , as well as the Dalton Highway in Alaska .
The recently completed Dempster Highway that links Tuktoyaktuk and Inuvik with the Yukon Territory and the rest of Canada also reaches the Arctic Ocean but is
not claimed as part of the Pan-American system . Several intra-North American routes have names that make no direct reference to the Pan-American Highway , in
part because some sections follow highways that are not up to full freeway standard : The CanAm Highway follows Interstate 25 from El Paso to U.S.
</item 11>

<item 12>
Pan-American Highway
In 2003 , Kevin Sanders , a long - distance rider , broke the Guinness World Record for the fastest traversal of the highway by motorcycle in 34 days . Photo
gallery ( edit ) The northern end of the Pan-American Highway at Deadhorse , Alaska Interstate 25 ( Pan-American Freeway ) approaching the Big I interchange in
Albuquerque , New Mexico , USA Pan-American Highway through San Martin , El Salvador . Another view of the Pan-American Highway in El Salvador . Pan-American
Highway in El Salvador between Lourdes and Santa Ana ; this flat 1.5 km long straight section can be used as an airstrip and it was used during El Salvador
Civil War . Highway in Guanacaste , Costa Rica ( going towards the Nicaraguan border , still many kilometres away . ) Pan-American Highway in Tres Rios , Costa
Rica , right before the toll plaza ( about 337 more km to go until the Panamanian border ) .
</item 12>

<item 13>
Pan-American Highway
The section of Interstate 35 in San Antonio , Texas is referred to as the Pan Am Expressway by locals . I - 35 is a northerly continuation of Mexico Highway 85
, the original official Mexican route , ending in Duluth , Minnesota , where Minnesota State Highway 61 continues to the Canada -- US border near Thunder Bay ,
Ontario . As a result , the Trans - Canada Highway from Alberta to Thunder Bay has been considered as a possible route for the Pan-American Highway . Interstate
25 in Albuquerque , New Mexico , was named the Pan-American Freeway , as an extension of highway 45 , the Mexican spur linking El Paso to the original route
along highway 85 north of Mexico City . This portion of I - 25 largely follows the historic Camino Real , and thus serves a culturally significant portion of
the Pan American system . Like I - 35 , the complete route of Interstate 25 is an official northerly continuation towards Alberta , where Highway 2 provides a
direct ( but unofficial ) link to the Alaska Highway . The Pan American Highway Association claims U.S.
</item 13>

<item 14>
Pan-American Highway
Other branches probably exist across the center of South America . Almost all Pan-American sections in Gran Buenos Aires are modern and fast main highways West
Access to Buenos Aires Brazil and Uruguay ( edit ) A continuation of the Pan-American Highway to the Brazilian cities of São Paulo and Rio de Janeiro uses a
ferry from Buenos Aires to Colonia in Uruguay and Uruguay Highway 1 to Montevideo . Uruguay Highway 9 and Brazil Highway 471 route to near Pelotas , from where
Brazil Highway 116 leads to Brazilian main cities . Guyana , Suriname and French Guyana ( edit ) The highway does not have official segments to Belize , Guyana
, Suriname and French Guiana , nor to any of the island nations in the Americas . However , highways from Venezuela link to Brazilian Trans - Amazonian highway
that provides a southwest entrance to Guyana , route to the coast , and follow a coastal route through Suriname to French Guiana . West Indies section ( edit )
Plans have been discussed for including the West Indies in the Pan American Highway system . According to these , a system of ferries would be established to
connect terminal points of the highway .
</item 14>

<item 15>
Pan-American Highway
Panamericana -- Pan American Highway -- in Pichincha , Ecuador , near Cashapamba Panamericana -- northern Peru near Pacasmayo Panamericana near Puerto De Lomas
, Peru Panamericana in the Atacama Desert northern Chile GMC Suburban traveled all of the Pan-American Highway . Patagonia , Chile . Panamericana - Pan American
Highway - in the Cordillera de los Andes , southern Ecuador , near to Catacocha , 2500m / 8000 ft Elev . National Route 7 -- Pan-American Highway in Junín ,
Buenos Aires , Argentina See also ( edit ) CANAMEX Corridor Continental 1 Trans - Siberian Highway Buenos Aires References ( edit ) Jump up ^ French : Route /
Autoroute Panaméricaine / Transaméricaine , Portuguese : Rodovia / Auto - estrada Pan-americana , Spanish : Autopista / Carretera / Ruta Panamericana Jump up ^
`` A Gap in the Andes : Image of the Day '' . earthobservatory.nasa.gov. 2015 - 04 - 02 .
</item 15>

<item 16>
Pan-American Highway
An additional route only partially complete is Interstate 69 which will eventually run northeasterly from the same Laredo border crossing to the Windsor -
Quebec City Corridor in Canada , the only NAFTA country where no official routes for the Pan-American Highway System have yet been defined . Northern section (
edit ) Alaska , Canada and the contiguous 48 States of the United States ( edit ) Interstate 35 in the U.S. state of Iowa . I - 35 is a de facto branch of the
Pan-American Highway In Canada , no particular road has been officially or unofficially designated as the Pan-American Highway ( the National Highway System ,
which includes but is not limited to the Trans - Canada Highway , is the country 's only official interprovincial highway system ) . However , some unofficial
claims have been made based on routes that are a natural extension of several key American highways that reach the Canada -- US border . British Columbia
Highway 97 and Highway 2 to Alberta both pick up where the southern end of the Alaska highway leaves off . Highway 97 becomes U.S. Route 97 at the Canada -- US
border and eventually ends at Interstate 5 in northern California .
</item 16>

<item 17>
Pan-American Highway
Contents ( hide ) 1 Development and construction 2 Countries served 3 Hemispheric overview 4 Northern section 4.1 Alaska , Canada and the contiguous 48 states
of the United States 4.2 Mexico 4.3 Central America 5 Darién Gap 6 Southern section 6.1 Colombia and Venezuela 6.2 Ecuador , Peru , Chile , Argentina and
Paraguay 6.3 Brazil and Uruguay 6.4 Guyana , Suriname and French Guyana 7 West Indies section 8 Art and culture 9 Photo gallery 10 See also 11 References 12
Sources 13 External links Development and construction ( edit ) The concept of an overland route from one tip of the Americas to the other was originally
proposed at the First Pan-American Conference in 1889 as a railroad ; however , this proposal was never realized . The idea of building a highway emerged at the
Fifth International Conference of American States in 1923 . The first conference regarding construction of the highway occurred on October 5 , 1925 .
</item 17>

<item 18>
Pan-American Highway
They barely succeeded in thrashing a passage through the extreme terrain . In 1979 a team led by Mark Smith drove standard production CJ7 - model Jeeps from
South to North , traversing the Gap - with difficulty . In June 1984 , Loren and Patty Upton took 741 days slogging , winching , chopping and digging their way
through the inhospitable jungles of the Darién Gap . One proposed option to bridge the gap is a short ferry link from Colombia to a new ferry port in Panama ,
with an extension of the existing Panama highway that would complete the highway without violating these environmental concerns . Southern section ( edit ) Main
article : Pan-American Highway ( South America ) A Vía PanAm shield sign is sometimes found on routes in South American countries ( such as Chile ) associated
with the Pan-American Highway . Sculpture of a native man standing at the entrance of Fusagasugá , Colombia , over the Highway 40 . Colombia and Venezuela (
edit ) The southern part of the highway begins in northwestern Colombia , from where it follows Colombia Highway 62 to Medellín .
</item 18>

<item 19>
Pan-American Highway
The first conference regarding construction of the highway occurred on October 5 , 1925 . Finally , on July 29 , 1937 , Argentina , Bolivia , Chile , Colombia ,
Costa Rica , El Salvador , Guatemala , Honduras , Mexico , Nicaragua , Panama , Peru , Canada , and the United States signed the Convention on the Pan-American
Highway , whereby they agreed to speedy construction , by all adequate means . In 1950 , Mexico became the first Latin American country to complete its portion
of the highway . Countries served ( edit ) Map of the Alaska Highway portion ( in red ) of the Pan-American Highway system . The Northern Pan-American Highway
travels through 9 countries : Canada ( unofficial ) United States ( interstate system official ) Mexico Guatemala El Salvador Honduras Nicaragua Costa Rica
Panama The Southern Pan-American Highway travels through 8 countries : Suriname Guyana Venezuela Colombia Ecuador Peru Chile Argentina Important spurs also lead
into 4 countries : Bolivia Brazil Paraguay Uruguay Hemispheric overview ( edit ) The Pan-American Highway system is physically mostly complete and extends in de
facto terms from Prudhoe Bay , Alaska , in North America to the lower reaches of South America .
</item 19>

<item 20>
Pan-American Highway
The road had formerly ended at Cañita , Panama , 110 miles ( 180 km ) north of its current end . United States government funding was particularly significant
to complete the high - level Bridge of the Americas over the Panama Canal , during the years when the canal was administered by the United States . Belize was
supposedly included in the route at one time , after it switched to driving on the right . Prior to independence , as British Honduras , it was the only Central
American country to drive on the left side of the road . Darién Gap ( edit ) Map of the Darién Gap and the break in the Pan-American Highway between Yaviza ,
Panama and Turbo , Colombia Main article : Darién Gap The Pan-American Highway is interrupted between Panama and Colombia by a 100 km ( 60 mi ) stretch of
marshland known as the Darién Gap . The highway terminates at Turbo , Colombia and Yaviza , Panama . Because of swamps , marshes , and rivers , construction
would be very expensive . Efforts have been made for decades to eliminate the gap in the Pan-American highway , but have been controversial .
</item 20>
=== END ITEM id=9f792efe503ef195 ===

=== ITEM id=eae09826a2c9b5c9 ===
Gold sentences and facts:
Sentence 0: Frederick King Keller (born 1954 in Buffalo, New York) is an American director, producer and screenwriter for film and television.
  Fact 0.0: Frederick King Keller was born in 1954.
  Fact 0.1: Frederick King Keller was born in Buffalo, New York.
  Fact 0.2: Frederick King Keller is an American director.
  Fact 0.3: Frederick King Keller is an American producer.
  Fact 0.4: Frederick King Keller is an American screenwriter.
  Fact 0.5: Frederick King Keller works in film and television.
Sentence 1: Ian Schneider (born October 3, 1992), is an independent American film director and screenwriter.
  Fact 1.0: Ian Schneider was born on October 3, 1992.
  Fact 1.1: Ian Schneider is an independent American film director.
  Fact 1.2: Ian Schneider is an American screenwriter.

Retrieved items:
<item 1>
Ian Schneider is an independent American director and screenwriter. Mary Sweeney, a longtime David Lynch collaborator, edited and produced *Twin Peaks*, *Lost
Highway*, *The Straight Story* and *Mulholland Drive*; she teaches at USC and chairs Film Independent. Angelo Badalamenti scored Lynch works and won a Grammy.
Brian Ralston, Nancy Schreiber and John Bailey are established composers/cinematographers; Bailey led the Motion Picture Academy. Jon Paul Puno is
</item 1>

<item 2>
Kevin D. Williamson
Kevin Daniel Williamson (born September 18, 1972) is the roving correspondent for "National Review."

 He is also the theater critic for "The New Criterion".

 He was previously deputy managing editor at "National Review".
</item 2>

<item 3>
Jonathan Kaplan
Jonathan Kaplan (born November 25, 1947) is an American film producer and director.

 His film "The Accused" (1988) earned actress Jodie Foster her first Oscar for Best Actress and was nominated for the Golden Bear at the 39th Berlin
International Film Festival.

 Kaplan received five Emmy nominations for his roles directing and producing "ER".
</item 3>

<item 4>
The Frost King
"The Frost King" was a short story about King Jack Frost written by 11-year-old Helen Keller.

 Keller's teacher, Anne Sullivan, had mentioned that the autumn leaves were "painted ruby, emerald, gold, crimson, and brown," and Keller, by her own account,
imagined fairies doing the work.

 Keller wrote a story about how a cask of jewels, being transported by fairy servants, had melted in the sun and covered the leaves.

 As a birthday gift, Keller sent the story to Michael Anagnos, head of the Perkins School for the Blind, who published the story in "The Mentor," the Perkins
alumni magazine.

 It was picked up by "The Goodson Gazette", a journal on deaf-blind education, based in Virginia.
</item 4>

<item 5>
Kurt Voss
Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.

 Voss's credits include Will Smith's debut "Where The Day Takes You"; the Justin Theroux, Alyssa Milano and Ice T action film "Below Utopia"; actress Jaime
Pressly's debut feature "", and rock and roll related films including "Down and Out with the Dolls" and "Ghost on The Highway: A Portrait of Jeffrey Lee Pierce
and The Gun Club".
</item 5>

<item 6>
Colby Keller
Colby Keller (born October 18, 1980) is an American visual artist, blogger, and pornographic film actor.

 His career in porn film started in 2004 at Sean Cody and has since expanded to include such studios as Cocksure Men, Randy Blue, Titan Men, Falcon, CockyBoys
and Men.com.

 Keller has amassed a large fan base with both his films and his long-standing blog, "The Big Shoe Diaries".

 He has been nominated for a number of awards and in 2013, World of Wonder awarded him the WOWie Award for Best Blog.

 Keller is nominated for 8 2015 Grabby Awards.

 Keller has also appeared in the short, Zolushka, a queer retelling of Cinderella and the popular series Capitol Hill both by the cult filmmaker Wes Hurley.
</item 6>

<item 7>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 7>

<item 8>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 8>

<item 9>
Austrian director-screenwriter Stefan Ruzowitzky made *The Inheritors* (1998), Austria’s unsuccessful Oscar submission, and *The Counterfeiters* (2007), a WWII
drama about Nazi forgery at Sachsenhausen that won the foreign-language-film Oscar; Devid Striesow played Bernhard Krüger. German director Wolfgang Becker is
known for *Good Bye, Lenin!* (2003), starring Daniel Brühl and Katrin Saß. Other entries
</item 9>

<item 10>
The entries profile filmmakers, producers, performers, and artists: Tim Bedore is a Chicago-born comedian; Rogue One (2016) depicts rebels stealing Death Star
plans; Frederick K. Keller, Peter Guber, Baltasar Kormákur, Steve Rash, Jonathan Kaplan, Kurt Voss, Jim Sharman, Barry Sandler, and Howard Rosenman are
directors or producers. Other highlights include Titan A.E.’s commercial failure; Vito Russo’s documentary; Scott Free’s founding by the
</item 10>

<item 11>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 11>

<item 12>
John Bailey (cinematographer)
John Ira Bailey, A.S.C. (born August 10, 1942) is an American cinematographer and film director best known for his collaborations with directors Paul Schrader,
Lawrence Kasdan, Michael Apted, and Ken Kwapis.

 In August 2017, Bailey was elected President of the Academy of Motion Picture Arts and Sciences for a four-year term.
</item 12>

<item 13>
Peter Guber
Howard Peter Guber (born March 1, 1942) is an executive, entrepreneur, educator, and author.

 He is Chairman and CEO of Mandalay Entertainment.

 Guber's most recent films from Mandalay Entertainment include "The Kids Are All Right", "Soul Surfer", and "Bernie".

 He has also produced "Batman", "The Witches of Eastwick", and "Flashdance."

 Guber's films have earned over $3 billion worldwide and 50 Academy Award nominations.
</item 13>

<item 14>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 14>

<item 15>
Frederick King Keller
Frederick King Keller (born 1954 in Buffalo, New York) is an American director, producer and screenwriter for film and television.

 He is also credited under the names Frederick K. Keller, Fred K. Keller and Fred Keller.

 He is the son of actor/screenwriter .

 His father was a television pioneer who produced and directed the first weekly dramatic series seen on television.Besides acting and directing in theater his
father also ran several art house movie theaters in Buffalo which the young Fred became intimately involved with and which formed the root of his cinematic
education.
</item 15>

<item 16>
Klete Keller
Klete D. Keller (born March 21, 1982) is an American former competition swimmer who won medals at the 2000 Summer Olympics and the 2004 Summer Olympics in the
400-meter freestyle and the 4×200-meter freestyle relay.

 In the 4×200-meter freestyle relay, Keller held off a charging Ian Thorpe in the anchor leg to win the race by 0.13 seconds.

 This was the first time Australia had been beaten in the event in over seven years.

 The American relay of Michael Phelps, Ryan Lochte, Peter Vanderkaay, and Keller are undefeated since the Athens games.

 Vanderkaay, Larsen Jensen, Erik Vendt, and Keller make up the core of the premier American mid-distance/distance freestyle swimmers.
</item 16>

<item 17>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 17>

<item 18>
Ian Schneider
Ian Schneider (born October 3, 1992), is an independent American film director and screenwriter.
</item 18>

<item 19>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 19>

<item 20>
John Biddle (yachting cinematographer)
John Scott Biddle (1925–2008) was a foremost yachting cinematographer and lecturer, establishing a film-making career that spanned more than forty years.

 His films captured not only the technical aspects of sailing but also the human story in events as tranquil as a Nova Scotia cruise and as grand as the
America's Cup Races.
</item 20>
=== END ITEM id=eae09826a2c9b5c9 ===

=== ITEM id=0fe3597a3bfced98 ===
Gold sentences and facts:
Sentence 0: Darby O'Gill and the Little People is a 1959 Walt Disney Productions feature film starring Albert Sharpe, Janet Munro, Sean Connery and Jimmy O'Dea, in a tale about a wily Irishman and his battle of wits with leprechauns.
  Fact 0.0: Darby O'Gill and the Little People is a feature film.
  Fact 0.1: Darby O'Gill and the Little People was made by Walt Disney Productions.
  Fact 0.2: Darby O'Gill and the Little People was released in 1959.
  Fact 0.3: Darby O'Gill and the Little People stars Albert Sharpe.
  Fact 0.4: Darby O'Gill and the Little People stars Janet Munro.
  Fact 0.5: Darby O'Gill and the Little People stars Sean Connery.
  Fact 0.6: Darby O'Gill and the Little People stars Jimmy O'Dea.
  Fact 0.7: Darby O'Gill and the Little People tells a tale about a wily Irishman.
  Fact 0.8: The Irishman in Darby O'Gill and the Little People has a battle of wits with leprechauns.
Sentence 1:  Produced by Walt Disney Pictures, Aamir Khan Productions and UTV Motion Pictures, it stars Aamir Khan as the father.
  Fact 1.0: The film named in this sentence was produced by Walt Disney Pictures.
  Fact 1.1: The film named in this sentence was produced by Aamir Khan Productions.
  Fact 1.2: The film named in this sentence was produced by UTV Motion Pictures.
  Fact 1.3: Aamir Khan stars as the father in the film named in this sentence.

Retrieved items:
<item 1>
Disney Renaissance
In the history of The Walt Disney Company, the Disney Renaissance refers to the era from 1989 to 1999 during which Walt Disney Feature Animation (renamed Walt
Disney Animation Studios in 2006) experienced a creative resurgence in producing successful animated films based on well-known stories, which restored public
and critical interest in The Walt Disney Company as a whole.

 During this era, the studio produced and released ten animated films: "The Little Mermaid" (1989), "The Rescuers Down Under" (1990), "Beauty and the Beast"
(1991), "Aladdin" (1992), "The Lion King" (1994), "Pocahontas" (1995), "The Hunchback of Notre Dame" (1996), "Hercules" (1997), "Mulan" (1998) and "Tarzan"
(1999).
</item 1>

<item 2>
Walt Disney Studios Motion Pictures
Walt Disney Studios Motion Pictures (formerly Buena Vista Pictures Distribution and Buena Vista Film Distribution Company) is an American film distributor owned
by The Walt Disney Company.

 Established in 1953 as Buena Vista Film Distribution Company, the company handles theatrical distribution, marketing and promotion for films produced and
released by the Walt Disney Studios, including Walt Disney Pictures, Walt Disney Animation Studios, Pixar Animation Studios, DisneyToon Studios, Marvel Studios,
Lucasfilm, Disneynature, and Touchstone Pictures.

 The division took on its current name in late 2007, which before that had been Buena Vista Pictures Distribution since 1987.
</item 2>

<item 3>
Return to Never Land
Return to Never Land (also known as Peter Pan 2 or Peter Pan In: Return to Never Land) is a 2002 American animated musical fantasy-adventure film produced by
Walt Disney Television Animation, and released by Walt Disney Pictures and distributed by Walt Disney Studios Motion Pictures.

 The film is a sequel to Walt Disney Feature Animation 1953 film "Peter Pan", It is based on J. M. Barrie's novel "Peter and Wendy", and had a worldwide gross
of $109 million.
</item 3>

<item 4>
Pinocchio (1940 film)
Pinocchio is a 1940 American animated musical fantasy film produced by Walt Disney Productions and based on the Italian children's novel "The Adventures of
Pinocchio" by Carlo Collodi.

 It was the second animated feature film produced by Disney, made after the success of "Snow White and the Seven Dwarfs" (1937).
</item 4>

<item 5>
Toy Story
Toy Story is a 1995 American computer-animated buddy comedy adventure film produced by Pixar Animation Studios for Walt Disney Pictures.

 The directorial debut of John Lasseter, "Toy Story" was the first feature-length computer-animated film and the first feature film produced by Pixar.

 Taking place in a world where anthropomorphic toys pretend to be lifeless whenever humans are present, the film's plot focuses on the relationship between
Woody, an old-fashioned pullstring cowboy doll (voiced by Tom Hanks), and Buzz Lightyear, an astronaut action figure (voiced by Tim Allen), as they evolve from
rivals competing for the affections of Andy, their owner, to friends who work together to be reunited with Andy as his family prepares to move to a new home.

 The screenplay was written by Joss Whedon, Andrew Stanton, Joel Cohen and Alec Sokolow, based on a story by Lasseter, Pete Docter, Stanton and Joe Ranft.

 The film features music by Randy Newman, and was executive-produced by Steve Jobs and Edwin Catmull.
</item 5>

<item 6>
Bambi
Bambi is a 1942 American animated film directed by David Hand (supervising a team of sequence directors), produced by Walt Disney and based on the book "Bambi,
a Life in the Woods" by Austrian author Felix Salten.

 The film was released by RKO Radio Pictures on August 13, 1942, and is the fifth Disney animated feature film.
</item 6>

<item 7>
Get a Horse!
Get a Horse!

 is a 2013 American 3D animated slapstick comedy short film, produced by Walt Disney Animation Studios.

 Combining black-and-white hand-drawn animation and color CGI animation, the short features the characters of the late 1920s "Mickey Mouse" cartoons, and
features archival recordings of Walt Disney in his posthumous role as Mickey Mouse.

 It is the first original Mickey Mouse theatrical animated short since "Runaway Brain" (1995), and the first appearance of Oswald the Lucky Rabbit in a Disney
animated production in 85 years.
</item 7>

<item 8>
Dangal (film)
Dangal (English: "Wrestling competition" ) is a 2016 Indian Hindi-language biographical sports drama film loosely based on the story of Mahavir Singh Phogat, an
amateur wrestler, who trains his daughters Geeta Phogat and Babita Kumari to be world-class wrestlers.

 It was directed by Nitesh Tiwari.

 Produced by Walt Disney Pictures, Aamir Khan Productions and UTV Motion Pictures, it stars Aamir Khan as the father.

 Both daughters go on to win medals at the 2010 Commonwealth Games.

 Babita won a silver medal at the Games, in the 51 kg class and gold at the 2014 Glasgow Games in the 55 kg class.

 In 2012, Geeta became the first Indian female wrestler to qualify for the Olympics.

 Mahavir's efforts inspired dozens of Indian women to take to wrestling.

 Fatima Sana Shaikh and Sanya Malhotra play the older selves of the sisters while Sakshi Tanwar plays their mother and Aparshakti Khurana, their cousin.
</item 8>

<item 9>
The Apple Dumpling Gang (film)
The Apple Dumpling Gang is a 1975 American comedy-western film produced by Walt Disney Productions about a slick gambler named Russell Donovan (Bill Bixby) who
is duped into taking care of a group of orphans who eventually strike gold during the California Gold Rush.
</item 9>

<item 10>
Walt Disney's Treasury of Classic Tales
Walt Disney's Treasury of Classic Tales is an American Sunday comic strip, which ran in newspapers from 13 July 1952 until 15 February 1987.

 Each story adapted a different Disney film, such as Darby O'Gill and the Little People, Peter Pan, or Davy Crockett.

 It was run in relatively few papers with 58 in 1957 and 55 in 1966 and was principally a vehicle for promoting new and re-released Disney films.
</item 10>

<item 11>
The Little Mermaid: Ariel's Beginning
The Little Mermaid: Ariel's Beginning (also known as The Little Mermaid III) is a 2008 animated fantasy feature film produced by Walt Disney Pictures and
DisneyToon Studios, and the direct-to-video prequel to Disney's 1989 film "The Little Mermaid".

 Directed by Peggy Holmes, the film's story is set before the events of the 1989 film and the , where all music has been banned from the underwater kingdom of
Atlantica by King Triton, and his youngest daughter Ariel attempts to challenge this law.

 The film features the voices of Jodi Benson, Samuel E. Wright, Sally Field, and Jim Cummings.

 Walt Disney Studios Home Entertainment released the film on August 26, 2008.

 The animated by Toon City Animation, Inc., to Walt Disney Animation Australia by 2008, unit director Pieter Lommerse, workbook supervisor Stephen Lumley,
clean-up director David Hardy, inbetween director Miles Jenkinson, effects director Marvin Petilla, supervising color stylist Jenny North and Aaron Stannard.

 The film contradicts certain events of the television series, implying that it is an independent installment of Disney's "The Little Mermaid" franchise.
</item 11>

<item 12>
Walt Disney Pictures
Walt Disney Pictures, Inc. is an American film production company and a subsidiary of Walt Disney Studios, owned by The Walt Disney Company.

 The division is based at the Walt Disney Studios in Burbank, California, and is the main producer of live-action feature films within the Walt Disney Studios
unit.

 It took on its current name in 1983.

 Today, in conjunction with the other units of Walt Disney Studios, Walt Disney Pictures is classified as one of Hollywood's "Big Six" film studios.

 Films produced by Walt Disney Animation Studios and Pixar Animation Studios are also released under this brand.
</item 12>

<item 13>
Home on the Range (2004 film)
Home on the Range is a 2004 American animated musical western comedy film produced by Walt Disney Feature Animation and released by Walt Disney Pictures.

 The 45th Disney animated feature film, it was the last 2D animated Disney film released until "The Princess and the Frog" in 2009.

 Named after the popular country song of the same name, "Home on the Range" features the voices of Roseanne Barr, Judi Dench, Jennifer Tilly, Cuba Gooding Jr.,
Randy Quaid, and Steve Buscemi.

 The film is set in the Old West, and centers on a mismatched trio of dairy cows—brash, adventurous Maggie; prim, proper Mrs. Caloway; and ditzy, happy-go-lucky
Grace.

 The three cows must capture an infamous cattle rustler named Alameda Slim for his bounty in order to save their idyllic farm from foreclosure.

 Aiding them in their quest is Lucky Jack, a feisty, peg-legged rabbit, but a selfish horse named Buck, eagerly working in the service of Rico, a famous bounty
hunter, seeks the glory for himself.
</item 13>

<item 14>
Mickey's Christmas Carol
Mickey's Christmas Carol is a 1983 American animated featurette produced by Walt Disney Productions and released by Buena Vista Distribution.

 It was directed and produced by Burny Mattinson.

 The cartoon is an adaptation of Charles Dickens' "A Christmas Carol", starring Scrooge McDuck as Ebenezer Scrooge.

 Many other Disney characters, primarily from the Mickey Mouse universe, "Robin Hood", and "The Adventures of Ichabod and Mr. Toad", were cast throughout the
film.
</item 14>

<item 15>
The Polar Bears
The Polar Bears is a 2012 3D computer animated short film presented by The Coca-Cola Company, produced by Ridley Scott, written by David Reynolds, and directed
by John Stevenson.

 The film features the voices of Lin-Manuel Miranda, Armie Hammer, Jonathan Adams, and Megyn Price.

 The film is based on Coca-Cola's iconic polar bears and was released on the company's website and YouTube channel on December 31, 2012.
</item 15>

<item 16>
Off His Rockers
Off His Rockers is an animated short film produced by Walt Disney Feature Animation and released in 1992.

 It was released theatrically accompanying the film "Honey, I Blew Up the Kid".

 The film started as a side project of director Barry Cook, who, at the time, was working at Walt Disney Feature Animation Florida.

 Starting with a core of six people, the project ended up involving most of the Florida studio's staff of 73 (and some in California), all of whom "donated"
their time to the project beyond their official duties.
</item 16>

<item 17>
Darby O'Gill and the Little People
Darby O'Gill and the Little People is a 1959 Walt Disney Productions feature film starring Albert Sharpe, Janet Munro, Sean Connery and Jimmy O'Dea, in a tale
about a wily Irishman and his battle of wits with leprechauns.

 The film was directed by Robert Stevenson and its screenplay written by Lawrence Edward Watkin after the books of Herminie Templeton Kavanagh.
</item 17>

<item 18>
Frankie Darro
Frankie Darro (born Frank Johnson, Jr.

 December 22, 1917 – December 25, 1976) was an American actor and later in his career a stuntman.

 He began his career as a child actor in silent films, progressed to lead roles and co-starring roles in adventure, western, dramatic, and comedy films, and
later became a character actor and voice-over artist.

 He is known for his role as Lampwick, the unlucky boy turned into a donkey in Walt Disney's 2nd animated feature, "Pinocchio", which was originally released in
February 1940.
</item 18>

<item 19>
The Rescuers Down Under
The Rescuers Down Under is a 1990 American animated comedy-drama adventure film produced by Walt Disney Feature Animation and released by Walt Disney Pictures
on November 16, 1990.

 The 29th Disney animated feature film, the film is the sequel to the 1977 animated film "The Rescuers", which was based on the novels of Margery Sharp.

 Set in the Australian Outback, the film centers on Bernard and Bianca traveling to Australia to save a boy named Cody from a villainous poacher in pursuit of
an endangered bird of prey.
</item 19>

<item 20>
List of Walt Disney Pictures films
This is a list of films released theatrically under the Walt Disney Pictures banner (known as that since 1983, with "Never Cry Wolf" as its first release) and
films released before that under the former name of the parent company, Walt Disney Productions (1929–1983).

 Most films listed here were distributed in the United States by the company's distribution division, Walt Disney Studios Motion Pictures (formerly known as
Buena Vista Distribution Company [1953–1987] and Buena Vista Pictures Distribution [1987–2007]).

 The Disney features produced before "Peter Pan" (1953) were originally distributed by RKO Radio Pictures, and are now distributed by Walt Disney Studios Motion
Pictures.
</item 20>
=== END ITEM id=0fe3597a3bfced98 ===
