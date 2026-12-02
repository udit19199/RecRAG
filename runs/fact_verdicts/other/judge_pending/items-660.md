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

=== ITEM id=39d2fea0ebf25124 ===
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
Charles John Biddle
Charles John Biddle (April 30, 1819 – September 28, 1873) was an American soldier, lawyer, congressman, and newspaper editor.
</item 3>

<item 4>
List of Continental Army units
The Continental Army was the national army of first the Thirteen Colonies, and then the independent United States, during the American Revolutionary War,
established by a resolution of the Congress on June 14, 1775, three days before the Battle of Bunker Hill, where it saw its first action under that title.

.

 The Continental Congress took a number of steps in the spring of 1775 to create the army in response to the Battles of Lexington and Concord in April and the
seizure of Fort Ticonderoga in May.

 The units composing the Continental Army changed frequently, especially in the first two years of the war.

 From 1777 to the close of the war, the organization of the Continental Army became progressively more systematic and sophisticated.

 The Continental Army that served at Yorktown in 1781 bore very little resemblance to the Continental Army that blockaded Boston in 1775.
</item 4>

<item 5>
Benedict Arnold
Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American
Continental Army, and later defected to the British Army.

 While a general on the American side, he obtained command of the fortifications at West Point, New York (which after 1802 would become the site of the U.S.
Military Academy), overlooking the cliffs at the Hudson River (upriver from British-occupied New York City), and planned to surrender them to British forces.

 This plan was exposed in September 1780.

 He was commissioned into the British Army as a brigadier general.
</item 5>

<item 6>
John André
John André (2 May 1750 – 2 October 1780) was a British Army officer hanged as a spy by the Continental Army during the American Revolutionary War for assisting
Benedict Arnold's attempted surrender of the fort at West Point, New York to the British.
</item 6>

<item 7>
William Farrar Smith
William Farrar Smith (February 17, 1824 – February 28, 1903), known as ‘Baldy’ Smith, was a Union general in the American Civil War, notable for attracting the
extremes of glory and blame.

 He was praised for his gallantry in the Seven Days Battles and the Battle of Antietam, but was demoted for insubordination after the disastrous defeat at the
Battle of Fredericksburg.

 As chief engineer of the Army of the Cumberland, he achieved recognition by restoring a supply line that saved that army from starvation and surrender, known
the “Cracker Line”, that helped Union troops to success in the Chattanooga Campaign in the autumn of 1863.

 Leading the first operation against Petersburg, Smith’s hesitation, possibly illness-related, cost the Union a prime opportunity for a quick end to the war,
and he was relieved of command.
</item 7>

<item 8>
Battle of Piqua
The Battle of Piqua, also known as the Battle of Pekowee or Pekowi, was part of the western campaign during the American Revolutionary War.

 Led by General George Rogers Clark, over 1,000 soldiers (among them Daniel Boone and Simon Kenton) crossed the Ohio River near present-day Cincinnati and
burned five Shawnee villages, including Old Chillicothe, along the Little Miami River.

 Peter Loramie's Store, a British trading post-located in what was later Fort Loramie, Ohio in Shelby County, Ohio-, was also burned by Clark's men.

 The Shawnee gradually withdrew during the first few days before finally engaging American forces 7 miles west of Springfield, Ohio on August 8, 1780.

 Joseph Rogers, a cousin of George Rogers Clark, had previously accompanied him to Kentucky and was later captured by the Shawnee near Maysville.

 Despite having been adopted by the tribe, he was killed during the battle while trying to join American forces.
</item 8>

<item 9>
John F. Anderson
John Francis Anderson was an officer in the Union Army during the American Civil War.

 When the war broke out, Anderson who was the son of Maine's former Governor Hugh J. Anderson was initially commissioned First Lieutenant in the militia; and on
September 2, 1861, Anderson became the adjutant of the 24th Regiment Massachusetts Volunteer Infantry.

 He was appointed to Maj. Gen. John G. Foster's staff as a major and an aide-de-camp on June 9, 1863 and served with that officer for most of the remainder of
the war, resigning on March 27, 1865.

 On December 11, 1866, President Andrew Johnson nominated Major Anderson to the honorary grade of brevet brigadier general, to rank from March 13, 1865 and the
United States Senate confirmed the award on February 6, 1867.
</item 9>

<item 10>
Benjamin Logan
Benjamin Logan (c.1742 – December 11, 1802) was an American pioneer, soldier, and politician from Shelby County, Kentucky.

 As colonel of the Kentucky County, Virginia militia during the American Revolutionary War, he was second-in-command of all the militia in Kentucky.

 He was also a leader in Kentucky's efforts to become a state.

 His brother, John Logan, was the first state treasurer of Kentucky.
</item 10>

<item 11>
Elliott Abrams
Elliott Abrams (born January 24, 1948) is a former American diplomat, lawyer and political scientist who served in foreign policy positions for Presidents
Ronald Reagan and George W. Bush.

 Abrams was convicted of withholding information from Congress about the Iran–Contra affair while serving under Reagan, but was pardoned by President George H.
W. Bush.
</item 11>

<item 12>
John Logan (pioneer)
John Logan (1747July 1807) was a pioneer and politician from the U.S. state of Virginia and later, Kentucky.

 He participated in Lord Dunmore's War in 1774, serving under his brother, Benjamin.

 After moving to Kentucky County, Virginia, he took part in several expeditions against the Shawnee, including some led by Daniel Boone, John Bowman, and George
Rogers Clark.

 After Kentucky County was split into three counties, Logan represented his home county, Lincoln in the Virginia House of Delegates and at several of the
conventions that effected the separation of Virginia from Kentucky.
</item 12>

<item 13>
Benjamin Lincoln
Benjamin Lincoln (January 24, 1733 (O.S. January 13, 1732) – May 9, 1810) was an American army officer.

 He served as a major general in the Continental Army during the American Revolutionary War.

 Lincoln is notable for being involved in three major surrenders during the war: his participation in the Battles of Saratoga (sustaining a wound shortly
afterward) contributed to John Burgoyne's surrender of a British army, he oversaw the largest American surrender of the war at the 1780 Siege of Charleston,
and, as George Washington's second in command, he formally accepted the British surrender at Yorktown.
</item 13>

<item 14>
Westervelt massacre
Ten of the seventeen settlers killed were members of the Westervelt family.

 The victims included men, women, and children.

 The Indians responsible for the massacre were allied to the British and received ₤5 for each victim's scalp cut off and returned to the British authorities.

 The Indians were thus awarded ₤85 by the British for massacring the Dutch settlers.

 The Westervelt Massacre had a chilling effect on the region.

 A number of settlers from Low Dutch Station joined Colonel George Rogers Clark's militia after the massacre.
</item 14>

<item 15>
Siege of Yorktown
The Siege of Yorktown, also known as the Battle of Yorktown, the Surrender at Yorktown, German Battle or the Siege of Little York, ending on October 19, 1781,
at Yorktown, Virginia, was a decisive victory by a combined force of American Continental Army troops led by General George Washington and French Army troops
led by the Comte de Rochambeau over a British Army commanded by British peer and Lieutenant General Charles Cornwallis.

 The culmination of the Yorktown campaign, the siege proved to be the last major land battle of the American Revolutionary War in the North American theater, as
the surrender by Cornwallis, and the capture of both him and his army, prompted the British government to negotiate an end to the conflict.

 The battle boosted faltering American morale and revived French enthusiasm for the war, as well as undermining popular support for the conflict in Great
Britain.
</item 15>

<item 16>
Lewis Nicola
Lewis Nicola (1717 – August 9, 1807) was an Irish-born American military officer, merchant, and writer who held various military and civilian positions
throughout his career.

 Nicola is most notable for authoring the Newburgh letter, which urged George Washington to assume a royal title.

 Born in Dublin, Ireland, Nicola had been an officer in the British Army, serving in Europe before immigrating to the Thirteen Colonies.

 Establishing a residence in Philadelphia with his family, Nicola opened a library in 1767 and was active in colonial philosophical organizations.

 As a result of his work to establish the American Philosophical Society, he was elected as one of its curators.

 When the American Revolution broke out, Nicola offered his services to the colonial government, which eventually appointed him to various positions with local
forces.
</item 16>

<item 17>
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
</item 17>

<item 18>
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
</item 18>

<item 19>
Joseph R. Anderson
Joseph Reid Anderson (February 16, 1813 – September 7, 1892) was an American civil engineer, industrialist, and soldier.

 During the American Civil War he served as a Confederate general, and his Tredegar Iron Company was a major source of munitions and ordnance for the
Confederate States Army.

 Starting with a small forge and rolling mill in the mid-1830s, It was a flourishing operation by 1843 when he leased it.

 He eventually bought the company outright in 1848 and forcefully and aggressively built Tredegar Iron Works into the South's largest and most significant iron
works.

 When the Civil War broke out he entered the Army as a Brigadier General in 1861.

 Shortly after he was wounded and then resigned from the Army returning to the iron works.

 It was the Confederacy's major (and for much of the war only) source of cannons and munitions, employing some 900 workers, most of whom slaves.

 His plant was confiscated by the United States In 1865, but returned to him in 1867 and he remained president until his death.

 Anderson was very active in local civic and political affairs.
</item 19>

<item 20>
Battle of Germantown
The Battle of Germantown was a major engagement in the Philadelphia campaign of the American Revolutionary War.

 It was fought on October 4, 1777, at Germantown, Pennsylvania, between the British Army led by Sir William Howe, and the American Continental Army, with the
2nd Canadian Regiment, under George Washington.
</item 20>
=== END ITEM id=39d2fea0ebf25124 ===

=== ITEM id=300e33165f1f251a ===
Gold sentences and facts:
Sentence 0: The culture of Australia is a Western culture , derived primarily from Britain but also influenced by the unique geography of Australia , the diverse input of Aboriginal , Torres Strait Islander and other Australian people . The British colonization of Australia began in 1788 , and waves of multi-ethnic migration followed . Evidence of a significant Anglo - Celtic heritage includes the predominance of the English language , the existence of a democratic system of government drawing upon the British traditions of Westminster Government , Parliamentarianism and constitutional monarchy , American constitutionalist and federalist traditions , Christianity as the dominant religion , and the popularity of sports originating in ( or influenced by ) the British Isles . Australian culture has diverged significantly since British settlement .
  Fact 0.0: The culture of Australia is a Western culture.
  Fact 0.1: The culture of Australia is derived primarily from Britain.
  Fact 0.2: The culture of Australia is also influenced by the unique geography of Australia.
  Fact 0.3: The culture of Australia is influenced by the diverse input of Aboriginal, Torres Strait Islander and other Australian people.
  Fact 0.4: British colonization of Australia began in 1788.
  Fact 0.5: Waves of multi-ethnic migration followed the British colonization of Australia.
  Fact 0.6: Evidence of a significant Anglo-Celtic heritage in Australia includes the predominance of the English language.
  Fact 0.7: Evidence of Anglo-Celtic heritage in Australia includes a democratic system of government drawing upon the British traditions of Westminster Government, Parliamentarianism and constitutional monarchy.
  Fact 0.8: Evidence of Anglo-Celtic heritage in Australia includes American constitutionalist and federalist traditions.
  Fact 0.9: Evidence of Anglo-Celtic heritage in Australia includes Christianity as the dominant religion.
  Fact 0.10: Evidence of Anglo-Celtic heritage in Australia includes the popularity of sports originating in (or influenced by) the British Isles.
  Fact 0.11: Australian culture has diverged significantly since British settlement.

Retrieved items:
<item 1>
Culture of Australia
By 2010 , the post-war immigration program had received more than 6.5 million migrants from every continent . The population tripled in the six decades to
around 21 million in 2010 , including people originating from 200 countries . More than 43 per cent of Australians were either born overseas or have one parent
who was born overseas . The population is highly urbanised , with more than 75 % of Australians living in urban centres , largely along the coast . Contemporary
Australia is a pluralistic society , rooted in liberal democratic traditions and espousing informality and egalitarianism as key societal values . While
strongly influenced by Anglo - Celtic origins , the culture of Australia has also been shaped by multi-ethnic migration which has influenced all aspects of
Australian life , including business , the arts , cuisine , sense of humour and sporting tastes . Contemporary Australia is also a culture that is profoundly
influenced by global movements of meaning and communication , including advertising culture . In turn , globalizing corporations from Holden to Exxon have
attempted to associate their brand with Australian cultural identity . This process intensified from the 1970s onwards .
</item 1>

<item 2>
Culture of Australia
The British colonization of Australia began in 1788 , and waves of multi-ethnic migration followed . Evidence of a significant Anglo - Celtic heritage includes
the predominance of the English language , the existence of a democratic system of government drawing upon the British traditions of Westminster Government ,
Parliamentarianism and constitutional monarchy , American constitutionalist and federalist traditions , Christianity as the dominant religion , and the
popularity of sports originating in ( or influenced by ) the British Isles . Australian culture has diverged significantly since British settlement . Aboriginal
people are believed to have arrived as early as 60,000 years ago , and evidence of Aboriginal art in Australia dates back at least 30,000 years . Several states
and territories had their origins as penal colonies , with the first British convicts arriving at Sydney Cove in 1788 . Stories of outlaws like the bushranger
Ned Kelly have endured in Australian music , cinema and literature . The Australian gold rushes from the 1850s brought wealth as well as new social tensions to
Australia , including the miners ' Eureka Stockade rebellion . The colonies established elected parliaments and rights for workers and women before most other
Western nations .
</item 2>

<item 3>
Australian culture is predominantly Western and derived from Britain, but shaped by Australia’s distinctive geography and its diverse peoples, including
Aboriginal and Torres Strait Islander communities. Indigenous cultural traditions are among the world’s oldest; their ancestors have lived in Australia for an
estimated 40,000–60,000 years. In 2006, Indigenous Australians numbered about 517,000 (2.5% of the population).
</item 3>

<item 4>
Culture of Australia
Multicultural immigration has increased Australia 's religious diversity . The proportion of the total population who are Christian fell from 71 % in 1996 to
around 61.1 % in 2011 , while people affiliated with non-Christian religions increased from around 3.5 % to 7.2 % over the same period . Buddhism increased most
rapidly from 1.1 % to 2.5 % . Increased immigration from South - East Asia has been a major factor in this growth , but Australians of Anglo - Celtic origin
have also shown increasing interest in Buddhism . Islam increased during the period from 1.1 % to 2.2 % with diverse communities concentrated mainly in Sydney
and Melbourne . The history of the Jews in Australia dates back to the First Fleet , which brought Jewish convicts to Sydney in 1788 . Today , many Jews in
Australia originated as refugees and Holocaust survivors who arrived during and after World War II . Hindus came to Australia as labourers and merchants during
the 19th century and numbers increased dramatically from the 1960s , more than doubling between 1996 and 2006 .
</item 4>

<item 5>
Culture of Australia
Although Sydney was initially used by the British as a place of banishment for prisoners , the arrival of the British laid the foundations for Australia 's
democratic institutions and rule of law , and introduced the long traditions of English literature , Western art and music , and Judeo - Christian ethics and
religious outlook to a new continent . The British Empire expanded across the whole continent and established six colonies . The colonies were originally penal
colonies , with the exception of South Australia , which was established as a `` free colony '' with no convicts and a vision for a territory with political and
religious freedoms , together with opportunities for wealth through business and pastoral investments . Contact between the indigenous Australians and the new
settlers ranged from cordiality to violent conflict , but the diseases brought by Europeans were devastating to Aboriginal populations and culture . According
to the historian Geoffrey Blainey , during the colonial period : `` Smallpox , measles , influenza and other new diseases swept from one Aboriginal camp to
another ... The main conqueror of Aborigines was to be disease and its ally , demoralisation . '' William Wentworth established Australia 's first political
party in 1835 to demand democratic government for New South Wales .
</item 5>

<item 6>
Aboriginal Australian culture is shaped by the Dreaming, encompassing ancestral creation stories, knowledge, practices, identity, and responsibilities.
Indigenous art, the boomerang, didgeridoo, and music are prominent symbols of modern Australia; Indigenous–non-Indigenous conflict and reconciliation have
inspired art and literature. British settlement began in Sydney in 1788. From the 1850s, Australian colonies formed democratic parliaments, and women gained
voting rights beginning in the 1890s
</item 6>

<item 7>
Culture of Australia
A 1967 referendum to include all Aborigines in the national electoral roll census was overwhelmingly approved by voters . In 1984 , a group of Pintupi people
who were living a traditional hunter - gatherer desert - dwelling life were tracked down in the Gibson Desert and brought into a settlement . They are believed
to have been the last uncontacted tribe . While the British cultural influence remained strong into the 21st century , other influences became increasingly
important . The Hawaiian sport of surfing was adopted in Australia where a beach culture and the locally developed surf lifesaving movement was already
burgeoning in the early 20th century . American pop culture and cinema were embraced in the 20th century , with country music and later rock and roll sweeping
Australia , aided by the new technology of television and a host of American content . The 1956 Melbourne Olympics announced a confident , prosperous post-war
nation , and new cultural icons like Australian country music star Slim Dusty and dadaist Barry Humphries expressed a uniquely Australian identity . Australia
's contemporary immigration program has two components : a program for skilled and family migrants and a humanitarian program for refugees and asylum seekers .
</item 7>

<item 8>
Australian culture blends British-derived institutions and traditions, ancient Aboriginal and Torres Strait Islander heritage, and increasingly diverse
migration. Its identity draws on egalitarianism, mateship, a “fair go,” underdog support, informality and ANZAC service, alongside debates about the “cultural
cringe,” anti-intellectualism and the “Lucky Country.” Indigenous Dreaming, art and languages remain vital amid reconciliation challenges. Federation,
democratic and women’s-rights reforms, multiculturalism, religious diversity
</item 8>

<item 9>
Culture of Australia
1 Indigenous music 5.6. 2 Folk music and national songs 5.6. 3 Classical music 5.6. 4 Popular music 5.7 Dance 5.8 Television 6 Religion 7 Public holidays 8
Cuisine 8.1 Beverages 9 Clothing and apparel 10 Sport 10.1 Cricket 10.2 Football codes 10.3 Water sports 10.4 Other sports 11 Folklore 12 Attitudes , beliefs
and stereotypes 13 References Development of Australian culture ( edit ) Main article : History of Australia A Luritja man demonstrating method of attack with
boomerang under cover of shield ( 1920 ) The oldest surviving cultural traditions in Australia -- and some of the oldest surviving cultural traditions on earth
-- are those of Australia 's Aboriginal and Torres Strait Islander peoples . Their ancestors have inhabited Australia for between 40,000 and 60,000 years ,
living a hunter - gatherer lifestyle . In 2006 , the Indigenous population was estimated at 517,000 people , or 2.5 per cent of the total population .
</item 9>

<item 10>
By 2010, Australia’s population had tripled to about 21 million, with migrants from over 200 countries; more than 43% were overseas-born or had an overseas-born
parent. Over 75% lived in coastal urban centres. Australian society is pluralistic, shaped by Anglo-Celtic traditions and diverse migration, and values liberal
democracy, informality and egalitarianism. Migration influences business, arts, food, humour and sport, while global communications and corporations
increasingly shape and use
</item 10>

<item 11>
Culture of Australia
These wars profoundly affected Australia 's sense of nationhood and a proud military legend developed around the spirit of Australia 's ANZAC troops , who came
to symbolise the virtues of mateship , courage and endurance for the nation . The Australian colonies had a period of extensive multi-ethnic immigration during
the Australian gold rushes of the latter half of the 19th century , but following Federation in 1901 , the Parliament instigated the White Australia Policy that
gave preference to British migrants and ensured that Australia remained a predominantly Anglo - Celtic society until well into the 20th Century . The post-World
War II immigration program saw the policy dismantled by successive governments , permitting large numbers of Southern European , and later Asian and Middle
Eastern migrants to arrive . The Menzies Government ( 1949 - 1966 ) and Holt Government dismantled the legal barriers to multi-ethnic immigration and by the
1970s , the Whitlam and Fraser Governments were promoting multiculturalism . Countries of birth of Australian estimated resident population , 2006 Some States
and Territories of Australia retained discriminatory laws relating to voting rights for Aborigines into the 1960s , at which point full legal equality was
established .
</item 11>

<item 12>
Culture of Australia
They established agricultural industries producing more familiar Western style produce . Queensland and New South Wales became Australia 's main beef cattle
producers , while dairy cattle farming is found in the southern states , predominantly in Victoria . Wheat and other grain crops are spread fairly evenly
throughout the mainland states . Sugar cane is also a major crop in Queensland and New South Wales . Fruit and vegetables are grown throughout Australia . ``
Meat and three veg '' , fish and chips , and the Australian meat pie continue to represent traditional meals for many Australians . The post-World War II
multicultural immigration program brought new flavours and influences , with waves of immigrants from Greece , Italy , Vietnam , China , and elsewhere bringing
about diversification of the typical diet consumed . Australia 's 11 million square kilometre fishing zone is the third largest in the world and allows for easy
access to seafood which significantly influences Australian cuisine . Clean ocean environments produce high quality seafoods .
</item 12>

<item 13>
Culture of Australia
Australia Government . Archived from the original on 5 February 2010 . Retrieved 16 February 2010 . Jump up ^ `` Film in Australia -- Australia 's Culture
Portal '' . Cultureandrecreation.gov.au . Archived from the original on 17 February 2011 . Retrieved 2011 - 01 - 29 . Jump up ^ `` Australia in Brief : Culture
and the arts -- Department of Foreign Affairs and Trade '' . Dfat.gov.au. 1 July 2008 . Archived from the original on 15 December 2010 . Retrieved 2011 - 01 -
29 . Jump up ^ Davidson , Jim ( 1989 ) . `` Tasmanian Gothic '' , Meanjin 48 ( 2 ) , pp. 307 -- 324 Jump up ^ Smith , Vivian ( 2009 ) . `` Australian Colonial
Poetry , 1788 -- 1888 '' . In Pierce , Peter . The Cambridge History of Australian Literature . Cambridge University Press . pp. 73 -- 92 .
</item 13>

<item 14>
Australia’s culture reflects British colonization from 1788, subsequent multi-ethnic migration, and Indigenous heritage dating back at least 60,000 years.
British influence shaped English, government, Christianity, and sports, though Australian culture developed distinctively. Convict colonies, bushranger stories,
and the 1850s gold rushes—including the Eureka Stockade rebellion—feature prominently. Australian colonies also pioneered elected parliaments and workers’ and
women’s rights.
</item 14>

<item 15>
Culture of Australia
In the mid 20th century , as pressure built to express a uniquely Australian identity in music , composers such as John Antill and Peter Sculthorpe drew
influence from nature and Aboriginal culture , and Richard Meale turned to south - east Asian music . Nigel Butterley combined his penchant for international
modernism with an own individual voice . By the beginning of the 1960s , Australian classical music erupted with influences , with composers incorporating
disparate elements into their work , ranging from Aboriginal and south - east Asian music and instruments , to American jazz and blues , to the belated
discovery of European atonality and the avant - garde . Composers like Don Banks , Don Kay , Malcolm Williamson and Colin Brumby epitomise this period . In
recent times composers including Liza Lim , Nigel Westlake , Ross Edwards , Graeme Koehne , Julian Cochran , Georges Lentz , Elena Kats - Chernin , Richard
Mills , Brett Dean and Carl Vine have embodied the pinnacle of established Australian composers .
</item 15>

<item 16>
Culture of Australia
The colonies established elected parliaments and rights for workers and women before most other Western nations . Federation in 1901 evidenced a growing sense
of national identity that had developed over the latter half of the 19th century , as seen in the works of the Heidelberg School painters and writers like Banjo
Paterson , Henry Lawson and Dorothea Mackellar . The World Wars profoundly altered Australia 's sense of identity , with World War I introducing the ANZAC
legend , and World War II seeing a reorientation from Britain to the United States as the nation 's foremost major ally . After the second war , 6.5 million
migrants from 200 nations brought immense new diversity , and Australians grew increasingly aware of their proximity to Asia . Over time , the diverse food ,
lifestyle and cultural practices of immigrants have been absorbed into mainstream Australian culture . Contents ( hide ) 1 Development of Australian culture 2
Symbols 3 Language 4 Humour 5 Arts 5.1 Literature 5.2 Theatre 5.3 Architecture 5.4 Visual arts 5.5 Cinema 5.6 Music 5.6. 1 Indigenous music 5.6.
</item 16>

<item 17>
Australia’s culture evolved from strong British influence toward a distinctive identity, shaped by Indigenous traditions, American popular culture, surfing and
television. The 1956 Melbourne Olympics reflected postwar confidence; Slim Dusty and Barry Humphries became cultural icons. In 1967, voters overwhelmingly
backed counting Aboriginal people in the national census; in 1984, the last known uncontacted Pintupi people were brought from the Gibson Desert to a
settlement. Immigration includes skilled and family migrants, refugees and asylum
</item 17>

<item 18>
Culture of Australia
Most Aboriginal Australians have a belief system based on the Dreaming , or Dreamtime , which refers both to a time when ancestral spirits created land and
culture , and to the knowledge and practices that define individual and community responsibilities and identity . Conflict and reconciliation between indigenous
and non-indigenous Australians has been a source of much art and literature in Australia , and ancient Aboriginal artistic styles and iconic inventions such as
the boomerang , the didgeridoo and Indigenous Australian music have become symbols of modern Australia . Governor Arthur Phillip hoists the British flag over
the new colony at Sydney in 1788 South Australian suffragette Catherine Helen Spence ( 1825 -- 1910 ) . The Australian colonies established democratic
parliaments from the 1850s and began to grant women the vote in the 1890s . The arrival of the first British settlers at what is now Sydney in 1788 introduced
Western civilisation to the Australian continent .
</item 18>

<item 19>
Culture of Australia
Culture of Australia - Wikipedia Culture of Australia Jump to : navigation , search Part of a series on the Culture of Australia History People ( show )
Australian people African Australian Albanian Australian American Australian Anglo - Celtic Australian Asian Australian Assyrian Australian Bosnian Australian
Chinese Australian Cornish Australian English Australian European Australian Filipino Australian Greek Australian Indian Australian Indigenous Australian Irish
Australian Italian Australian Japanese Australian Jewish Australian Korean Australian Latin American Australian Lebanese Australian Macedonian Australian
Pakistani Australian Scottish Australian Serbian Australian South African Australian Sudanese Australian Taiwanese Australian Welsh Australian Languages
Traditions ( show ) Humour Mythology and folklore ( show ) Mythology folklore Cuisine Festivals Religion ( show ) Aboriginal Christianity ( Roman Catholic
Anglican Uniting Church Presbyterian Baptist Lutheran Coptic Orthodox more ) Buddhism Islam Sikhism Judaism Hinduism Bahá'í Faith Irreligion Art ( show )
Architecture Literature ( show ) Comic books Music and performing arts ( show ) Music Performing arts Media ( show ) Radio Television Cinema Sport Monuments (
show ) World Heritage Sites Symbols ( show ) Flag Coat of arms Australia portal The culture of Australia is a Western culture , derived primarily from Britain
but also influenced by the unique geography of Australia , the diverse input of Aboriginal , Torres Strait Islander and other Australian people .
</item 19>

<item 20>
Culture of Australia
Hyde Park Barracks , Sydney Convict architecture at Port Arthur , Tasmania Interior of St Mary 's Cathedral , Sydney The Royal Exhibition Building , Melbourne
Birdsville Hotel , an Australian pub in outback Queensland Parliament House , Canberra Federation Bungalow in Killara , Sydney A typical Queenslander house in
Brisbane Visual arts ( edit ) Main article : Visual arts of Australia See also : Indigenous Australian art Bradshaws in the Kimberley region of Western
Australia Sunbaker ( 1937 ) , an iconic photograph by Max Dupain Aboriginal rock art is the oldest continuous art tradition in the world , dating as far back as
60,000 years . From the Bradshaw and Wondjina imagery in the Kimberley to the Sydney rock engravings , it is spread across hundreds of thousands of sites ,
making Australia the richest continent in terms of prehistoric art . 19th century Indigenous activist William Barak painted ceremonial scenes , such as
corroborees . The Hermannsburg School , led by Albert Namatjira , received national fame in the 1950s for their desert watercolours . Leading critic Robert
Hughes saw contemporary Indigenous art as `` the last great art movement of the 20th century '' .
</item 20>
=== END ITEM id=300e33165f1f251a ===

=== ITEM id=dcd82569dd58fb95 ===
Gold sentences and facts:
Sentence 0:  The body that was to become the Gran i General Consell was founded in 1249, and the Consell was abolished on 22 July 1718 by Philip V, empowered by the Nova Planta Decree of Majorca and Ibiza (28 November 1715).
  Fact 0.0: The body that was to become the Gran i General Consell was founded in 1249.
  Fact 0.1: The Consell was abolished on 22 July 1718.
  Fact 0.2: The Consell was abolished by Philip V.
  Fact 0.3: Philip V was empowered by the Nova Planta Decree of Majorca and Ibiza.
  Fact 0.4: The Nova Planta Decree of Majorca and Ibiza is dated 28 November 1715.
Sentence 1: Philip V (Spanish: "Felipe V" , French: "Philippe" , Italian: "Filippo" ; 19 December 1683 – 9 July 1746) was King of Spain from 1 November 1700 to 15 January 1724, when he abdicated in favour of his son Louis, and from 6 September 1724, when he reassumed the throne upon his son's death, to his own death 9 July 1746.
  Fact 1.0: Philip V's Spanish name is Felipe V.
  Fact 1.1: Philip V's French name is Philippe.
  Fact 1.2: Philip V's Italian name is Filippo.
  Fact 1.3: Philip V was born on 19 December 1683.
  Fact 1.4: Philip V died on 9 July 1746.
  Fact 1.5: Philip V was King of Spain from 1 November 1700 to 15 January 1724.
  Fact 1.6: Philip V abdicated in favour of his son Louis on 15 January 1724.
  Fact 1.7: Philip V reassumed the Spanish throne on 6 September 1724, upon his son's death.
  Fact 1.8: Philip V was King of Spain from 6 September 1724 until his death on 9 July 1746.

Retrieved items:
<item 1>
Lord Cardross
His son, the fourth Lord, succeeded his kinsman in the earldom of Buchan in 1695.

 However, it was not until 1698 that his claim was established by the Scottish Parliament.

 For further history of the title, see Earl of Buchan.
</item 1>

<item 2>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion.

 Under common law, the Crown is inherited by a sovereign's children or by a childless sovereign's nearest collateral line.

 The Bill of Rights 1689 and the Act of Settlement 1701, restrict succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that
are in "communion with the Church of England".

 Spouses of Roman Catholics were disqualified from 1689 until the law was amended in 2015.

 Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 2>

<item 3>
Eric III of Denmark
Eric III Lamb (Danish: "Erik III Lam" ) (  1120 – 27 August 1146) was the King of Denmark from 1137 until 1146.

 He was the grandson of Eric I of Denmark and the nephew of Eric II of Denmark, whom he succeeded on the throne.

 He abdicated in 1146, as the first and only Danish monarch to do so.

 His succession led to a period of civil war between Sweyn III, Canute V, and Valdemar I.
</item 3>

<item 4>
Christopher I of Denmark
Christopher I (Danish: "Christoffer I" ) (1219 – 29 May 1259) was King of Denmark between 1252 and 1259.

 He was the son of Valdemar II of Denmark by his wife, Infanta Berengária of Portugal.

 He succeeded his brothers Eric IV Plovpenning and Abel of Denmark on the throne.

 Christopher was elected King upon the death of his older brother Abel in the summer of 1252.

 He was crowned at Lund Cathedral on Christmas Day 1252.
</item 4>

<item 5>
Gheorghe Tătărescu
During his first time in office, he moved closer to King Carol II, leading an ambivalent policy toward the fascist Iron Guard and ultimately becoming
instrumental in establishing the authoritarian and corporatist regime around the National Renaissance Front.

 In 1940, he accepted the cession of Bessarabia and Northern Bukovina to the Soviet Union, and consequently had to resign.
</item 5>

<item 6>
Karl Anselm, 4th Prince of Thurn and Taxis
Karl Anselm, 4th Prince of Thurn and Taxis, full German name: "Karl Anselm Fürst von Thurn und Taxis" (2 June 1733, Frankfurt am Main, Free Imperial City of
Frankfurt, Holy Roman Empire – 13 November 1805, Winzer bei Regensburg, Electorate of Bavaria, Holy Roman Empire) was the fourth Prince of Thurn and Taxis,
Postmaster General of the Imperial Reichspost, and Head of the Princely House of Thurn and Taxis from 17 March 1773 until his death on 13 November 1805.

 Karl Anselm served as "Prinzipalkommissar" at the Perpetual Imperial Diet in Regensburg for Joseph II, Holy Roman Emperor and Francis II, Holy Roman Emperor
from 1773 to 1797.
</item 6>

<item 7>
Gran i General Consell
The Gran i General Consell (Catalan: "Great and General Council") was the supreme political, administrative, and representative organ of the Kingdom of Majorca.

 Since the Kingdom of Majorca did not have courts, the Gran i General Consell took over most of the functions they would otherwise have had, including the role
of a representative body.

 The Gran i General Consell evolved from the Catalan municipal councils, especially that of the City of Majorca (present-day Palma de Mallorca.

 The body that was to become the Gran i General Consell was founded in 1249, and the Consell was abolished on 22 July 1718 by Philip V, empowered by the Nova
Planta Decree of Majorca and Ibiza (28 November 1715).

 At the same time, all other separate Majorcan institutions were dissolved.
</item 7>

<item 8>
Edmund Mortimer, 5th Earl of March
Edmund de Mortimer, 5th Earl of March and 7th Earl of Ulster (6 November 1391 – 18 January 1425) was an English nobleman.

 A great-great-grandson of King Edward III of England, he was heir presumptive to King Richard II of England, his first cousin twice removed, when Richard II
was deposed in favour of Henry IV.

 Edmund Mortimer's claim to the throne was the basis of rebellions and plots against Henry IV and his son Henry V, and was later taken up by the House of York
in the Wars of the Roses, though Mortimer himself was an important and loyal vassal of Henry V and Henry VI.

 Edmund Mortimer was the last Earl of March of the Mortimer family.
</item 8>

<item 9>
Pier Luigi de Borgia, 1st duke of Gandía
Pier Luigi de Borgia, 1st duke of Gandía (Spanish: "Pedro Luis de Borja" , Latin: "Petrus Ludovicus de Boria" ) (1458 or 1460–1488 or 1491) was a Valencian
noble.

 Pier Luigi was the son of Cardinal Rodrigo Borgia (later Pope Alexander VI), and half-brother of Cesare Borgia, Gioffre Borgia, Giovanni Borgia and Lucrezia
Borgia.
</item 9>

<item 10>
Eric IV of Denmark
Eric IV, also known as Eric Ploughpenny or Eric Plowpenny (Danish: "Erik Plovpenning" ), (  1216 – 10 August 1250) was king of Denmark from 1241 until his death
in 1250.

 He was the son of King Valdemar II by his wife, Berengaria of Portugal, and brother of King Abel and King Christopher I.
</item 10>

<item 11>
Duke of Bedford
He regained the earldom in 1485 when his nephew Henry VII came to the throne and was elevated to the dukedom the same year.

 He had no legitimate children and the titles became extinct on his death in 1495.
</item 11>

<item 12>
Constance, Queen of Sicily
Constance (2 November 1154 – 27 November 1198) was Queen regnant of Sicily in 1194–98, jointly with her spouse from 1194 to 1197, and with her infant son
Frederick II, Holy Roman Emperor, in 1198, as the heiress of the Norman kings of Sicily.

 She was also Holy Roman Empress by marriage to Henry VI, Holy Roman Emperor.
</item 12>

<item 13>
Levan of Imereti
Levan (Georgian: ლევანი ) (1573–1590), of the Bagrationi Dynasty, was a king of Imereti from 1585 to 1588.

 He succeeded on the death of his father, George II, in 1585 when he was twelve years old.

 With his ascend to the throne, Leon faced a revolt by his own uncle, Constantine, who defied the royal authority and took control of Upper Imereti.

 Leon made an alliance with the Mingrelian prince Mamia IV Dadiani, married his sister Marekhi, and forced Constantine to surrender in 1587.

 A year later, Imereti was invaded by Simon I, the resurgent king of Kartli in eastern Georgia, who sought to reunify all Georgian lands under his crown.

 Leon was forced to flee to the highland province of Lechkhumi, but was soon able to resume the throne after Simon had to return to Kartli.
</item 13>

<item 14>
House of Hanover
The House of Hanover (or the Hanoverians ; German: "Haus Hannover" ) is a German royal dynasty that ruled the Electorate and then the Kingdom of Hanover, and
that also provided monarchs of Great Britain and Ireland from 1714 and ruled the United Kingdom until the death of Queen Victoria in 1901.

 Upon Victoria's death, the British throne passed to her eldest son Edward VII, a member of the House of Saxe-Coburg and Gotha through his father.
</item 14>

<item 15>
Line of succession to the former Romanian throne
The succession order to the throne of the Romanian monarchy, abolished since 1947, was regulated by the monarchical constitution of 1923 and the 1884 Law of the
Romanian Royal House Rules enacted pursuant to the 1866 Constitution of Romania which had confirmed the enthronement of Prince Karl (Carol) of
Hohenzollern-Sigmaringen.

 The defunct 1923 Constitution stipulated Salic law, according to which the throne was hereditary in King Carol I's legitimate descent and, if his male issue
failed, in the descent of his brothers of the Sigmaringen princely branch of the House of Hohenzollern, according to agnatic primogeniture and to the perpetual
exclusion of females and their descendants.

 The last monarch to reign in Romania was King Michael I, who was born in 1921, abdicated his throne on 30 December 1947 under coercion, and went into exile in
Switzerland.
</item 15>

<item 16>
Duke of Bedford
Duke of Bedford (named after Bedford, England) is a title that has been created six times (for five distinct people) in the Peerage of England.

 The first and second creations came in 1414 in favour of Henry IV's third son, John, who later served as regent of France.

 He was made Earl of Kendal at the same time and was made Earl of Richmond later the same year.

 The titles became extinct on his death in 1435.

 The third creation came in 1470 in favour of George Neville, nephew of Warwick the Kingmaker.

 He was deprived of the title by Act of Parliament in 1478.

 The fourth creation came 1478 in favour of George, the third son of Edward IV.

 He died the following year at the age of two.

 The fifth creation came in 1485 in favour of Jasper Tudor, half-brother of Henry VI and uncle of Henry VII.

 He had already been created Earl of Pembroke in 1452.

 However, as he was a Lancastrian, his title was forfeited between 1461 and 1485 during the predominance of the House of York.
</item 16>

<item 17>
Philip V of Spain
Philip V (Spanish: "Felipe V" , French: "Philippe" , Italian: "Filippo" ; 19 December 1683 – 9 July 1746) was King of Spain from 1 November 1700 to 15 January
1724, when he abdicated in favour of his son Louis, and from 6 September 1724, when he reassumed the throne upon his son's death, to his own death 9 July 1746.
</item 17>

<item 18>
Ernest Augustus, King of Hanover
Ernest Augustus (5 June 1771 – 18 November 1851) was King of Hanover from 20 June 1837 until his death.

 He was the fifth son and eighth child of King George III of the United Kingdom and Hanover.

 As a fifth son, Ernest seemed unlikely to become a monarch, but none of his four elder brothers had a legitimate son who survived infancy.

 The Salic Law, which barred succession to or through a female, prevailed in Hanover; therefore, when his elder brother King William IV died in 1837, Ernest
succeeded him as King of Hanover.

 In the United Kingdom the succession to the monarchy was determined by primogeniture and his niece Victoria succeeded to the throne, thus ending the personal
union between the British Isles and Hanover that had existed since 1714.
</item 18>

<item 19>
Viscount Galway
Viscount Galway is a title that has been created once in the Peerage of England and thrice in the Peerage of Ireland.

 The first creation came in the Peerage of England in 1628 in favour of Richard Burke, 4th Earl of Clanricarde.

 He was made Earl of St Albans at the same time (see the Earl of Clanricarde for more information on this creation).

 The second creation came in the Peerage of Ireland in 1687 in favour of Ulick Bourke.

 He was made Baron Tyaquin at the same time, also in the Peerage of Ireland.

 However, both titles became extinct on his early death in 1691.

 The third creation came in the Peerage of Ireland in 1692 in favour of the French soldier and diplomat Henry de Massue, Marquis de Ruvigny.

 He was made Earl of Galway in 1697.

 However, both titles became extinct on his death in 1720.
</item 19>

<item 20>
Pedro Luis de Borja Lanzol de Romaní
Pedro Luis de Borja Lanzol de Romaní, O.S.Io.Hieros.

 (1472–1511) was a Roman Catholic cardinal and cardinal-nephew and papal military leader.

 He received a wide variety of sinecures during the papacy of his great-uncle, Pope Alexander VI, but was exiled to Naples on the election of Borja rival Pope
Julius II.

 Borja also fought with the Knights Hospitaller in Jerusalem and Rhodes.
</item 20>
=== END ITEM id=dcd82569dd58fb95 ===
